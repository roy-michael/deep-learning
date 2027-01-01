"""Question 1 — Learning Visual Representations Without Labels.

Edit and debug this file directly in your IDE.
When ready, run `sync_to_notebook.py` to sync marked `# >>> CELL: ...` blocks
back into the matching cells of `DL-HW4.ipynb`.
"""

import argparse
import copy
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path
from sys import path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.datasets import CIFAR100

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type == "cpu":
    torch.set_num_threads(min(4, torch.get_num_threads()))

# Fixed experiment configuration
SEED = 42
SPLIT_SEED = 2027
DATA_ROOT = Path(__file__).resolve().parent / "data"
USE_PARQUET_MIRROR = False  # Set True only if the usual download is unavailable.

IMAGES_PER_BASE_CLASS = 500
EPOCHS = 10
BATCH_SIZE = 128
EMBED_DIM = 64
PATCH_SIZE = 8
DEPTH = 2
NUM_HEADS = 4
LR = 1e-3
WEIGHT_DECAY = 0.01
TEMPERATURE = 0.2
MAX_GRAD_NORM = 5.0

SHOTS = (1, 5, 10, 20)
N_WAY = 5
N_QUERY = 15
N_EPISODES = 100
METHODS = ("random", "supervised", "self_supervised")
METHOD_NAMES = {
    "random": "Random",
    "supervised": "Supervised",
    "self_supervised": "Self-supervised",
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Dataset Loading & Preprocessing
# ---------------------------------------------------------------------------
def maybe_download_parquet_mirror():
    if USE_PARQUET_MIRROR:
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        for split in ("train", "test"):
            path = DATA_ROOT / f"{split}.parquet"
            if not path.exists():
                url = (
                    "https://huggingface.co/datasets/uoft-cs/cifar100/resolve/main/"
                    f"cifar100/{split}-00000-of-00001.parquet"
                )
                tmp = path.with_suffix(".part")
                subprocess.run(
                    ["curl", "-fL", "--retry", "2", "-o", str(tmp), url],
                    check=True,
                )
                tmp.replace(path)


def load_cifar(root):
    # Optional verified Hugging Face mirror, used in the CPU pilot because the
    # original archive server was slow. Otherwise torchvision downloads CIFAR-100.
    paths = [Path(root) / f"{s}.parquet" for s in ("train", "test")]
    if all(p.exists() for p in paths):
        from io import BytesIO
        from PIL import Image
        import pyarrow.parquet as pq

        expected = [
            "694865d6b990e234804f01268586c41e88bcbbb75e20858432c05ad4081aca23",
            "98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68",
        ]
        for path, digest in zip(paths, expected):
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f"CIFAR-100 mirror checksum mismatch: {path}")
        decoded = []
        for path in paths:
            table = pq.read_table(path)
            names = json.loads(table.schema.metadata[b"huggingface"])["info"][
                "features"
            ]["fine_label"]["names"]
            names[26] = "crab"  # Typo in mirror metadata; class index unchanged.
            imgs = np.stack(
                [
                    np.asarray(Image.open(BytesIO(r["bytes"])).convert("RGB"))
                    for r in table["img"].to_pylist()
                ]
            )
            y = table["fine_label"].to_numpy()
            coarse = table["coarse_label"].to_numpy()
            decoded.append((imgs, y, coarse, names))
        a, b = decoded
        assert len(a[0]) == 50000 and len(b[0]) == 10000
        return a[0], a[1], b[0], b[1], a[2], a[3]
    # A supplied official archive is checked by torchvision before extraction.
    train = CIFAR100(root=root, train=True, download=True)
    test = CIFAR100(root=root, train=False, download=True)
    # The official Python files contain both fine and coarse labels.
    import pickle

    with (Path(root) / "cifar-100-python" / "train").open("rb") as f:
        coarse = np.array(pickle.load(f, encoding="latin1")["coarse_labels"])
    return (
        train.data,
        np.array(train.targets),
        test.data,
        np.array(test.targets),
        coarse,
        train.classes,
    )


def class_split(y, coarse, seed=2027):
    rng = np.random.default_rng(seed)
    base, val, novel = [], [], []
    for g in sorted(np.unique(coarse)):
        classes = np.unique(y[coarse == g])
        assert len(classes) == 5
        classes = rng.permutation(classes)
        base.extend(classes[:3])
        val.extend(classes[3:4])
        novel.extend(classes[4:])
    base, val, novel = [sorted(map(int, p)) for p in (base, val, novel)]
    assert [len(p) for p in (base, val, novel)] == [60, 20, 20]
    assert len(set(base + val + novel)) == 100
    return base, val, novel


def base_indices(y, classes, per_class, seed):
    rng = np.random.default_rng(seed)
    indices = []
    for c in classes:
        idx = np.where(y == c)[0]
        assert 0 < per_class <= len(idx)
        indices.extend(rng.choice(idx, per_class, replace=False))
    return np.array(indices, dtype=np.int64)


def to_images(x):
    return torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2)


# ---------------------------------------------------------------------------
# Data Augmentation & Normalization
# ---------------------------------------------------------------------------
def normalize(x):
    # Fixed preprocessing, independent of held-out classes.
    return (x - 0.5) / 0.25


def augment(x):
    """Independent vectorized crop/flip/color jitter for each input image.
    x is float NCHW in [0,1]. Crop is square with a side in [0.65,1].
    """
    n = len(x)
    dev = x.device
    scale = 0.65 + 0.35 * torch.rand(n, device=dev)
    dx = (2 * torch.rand(n, device=dev) - 1) * (1 - scale)
    dy = (2 * torch.rand(n, device=dev) - 1) * (1 - scale)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1] = scale * flip, scale
    theta[:, 0, 2], theta[:, 1, 2] = dx, dy
    x = F.grid_sample(
        x,
        F.affine_grid(theta, x.shape, align_corners=False),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    shape = (n, 1, 1, 1)
    # Independent brightness, contrast, saturation and occasional grayscale.
    x = x * (0.8 + 0.4 * torch.rand(shape, device=dev))
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = mean + (x - mean) * (0.7 + 0.6 * torch.rand(shape, device=dev))
    gray = (
            x * torch.tensor([0.299, 0.587, 0.114], device=dev)[None, :, None, None]
    ).sum(1, keepdim=True)
    saturation = 0.5 + torch.rand(shape, device=dev)
    saturation = saturation * (torch.rand(shape, device=dev) >= 0.15)
    x = gray + saturation * (x - gray)
    return normalize(x.clamp(0, 1))


# ---------------------------------------------------------------------------
# Vision Transformer (TODO)
# ---------------------------------------------------------------------------
# ### Vision Transformer
#
# Given an input image $x\in\mathbb{R}^{3\times H\times W}$, a Vision Transformer divides it into $N=HW/P^2$ non-overlapping patches of size $P\times P$. Let $x_i\in\mathbb{R}^{3P^2}$ be the flattened $i$-th patch. A shared linear projection maps each patch into an embedding space of dimension $d$:
#
# $$e_i=W_p x_i+b_p,\qquad W_p\in\mathbb{R}^{d\times3P^2}.$$
#
# The sequence is augmented with a learnable classification token $e_{\mathrm{CLS}}$ and learnable positional embeddings $E_{\mathrm{pos}}$:
#
# $$Z^{(0)}=[e_{\mathrm{CLS}};e_1;\ldots;e_N]+E_{\mathrm{pos}},\qquad Z^{(0)}\in\mathbb{R}^{(N+1)\times d}.$$
#
# A stack of $L$ Transformer encoder blocks processes this sequence. In a pre-normalization block, the updates are
#
# $$
# \begin{aligned}
# U^{(\ell)} &= Z^{(\ell-1)}+\operatorname{MSA}\bigl(\operatorname{LN}(Z^{(\ell-1)})\bigr),\\
# Z^{(\ell)} &= U^{(\ell)}+\operatorname{MLP}\bigl(\operatorname{LN}(U^{(\ell)})\bigr),
# \end{aligned}
# $$
#
# where MSA denotes multi-head self-attention and LN denotes layer normalization. The image representation is obtained from the final CLS token:
#
# $$f_\theta(x)=\operatorname{LN}(Z^{(L)}_0)\in\mathbb{R}^d.$$
#
# Implement the ViT encoder below using the following architecture.
#
# | Component                   | Configuration |
# | :---                        | :--- |
# | Input image                 | $3\times32\times32$ |
# | Patch size                  | $P=8$ ($N=16$ patches) |
# | Embedding dimension         | $d=64$ |
# | Transformer encoder blocks  | $L=2$ |
# | Attention heads             | $4$ |
# | Feed-forward dimension      | $128$ |
# | Activation                  | GELU |
# | Dropout                     | $0$ |
#

# Do not use a pretrained ViT or include a task-specific head in the encoder.
#
# >>> CELL: hw4-13 (TinyViT)
# TODO: Implement the Vision Transformer
class TinyViT(nn.Module):
    def __init__(self, dim=64, depth=2, patch=8, heads=4):
        super().__init__()

        # TODO: DEVICE!!

        std = 0.02
        mean = 0.0
        image_width = 32 # Input image $3\times32\times32$ |
        N = (image_width // patch) ** 2

        # Define layers

        # patch embedding,
        # The patch projection is implemented using a strided convolution with kernel size and stride $P$.
        self._patch_embeddings = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)

        # CLS token,
        self._cls = nn.Parameter(torch.empty(1, 1, dim))

        # positional embeddings,
        self._positional_embeddings = nn.Parameter(torch.empty(1, N + 1, dim))

        # Initialize the CLS and positional embeddings from a truncated normal distribution with standard deviation 0.02.
        nn.init.trunc_normal_(self._cls, mean=mean, std=std)
        nn.init.trunc_normal_(self._positional_embeddings, mean=mean, std=std)

        # Transformer encoder
        # Use `nn.TransformerEncoderLayer` with `batch_first=True` and `norm_first=True`;
        # the encoder layers should be initialized independently.
        # The encoder receives a batch of shape $(B,3,32,32)$ and returns a tensor of shape $(B,64)$.
        self._encoder_layers = nn.ModuleList([nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=128,
            batch_first=True,
            norm_first=True,
            activation="gelu",
            dropout=0.0
        ) for _ in range(depth)])

        # | Transformer encoder blocks  | $L=2$ |

        # and final normalization.
        self._normalize = nn.LayerNorm(dim)


        # raise NotImplementedError("Implement TinyViT.__init__")

    def forward(self, x):
        # x: (B, 3, 32, 32)
        patch_proj = self._patch_embeddings(x).flatten(2)

        cls = self._cls.expand(x.shape[0], -1, -1)  # (B, 1, dim)
        patches = patch_proj.transpose(1, 2)  # (B, 16, dim)
        z_0 = torch.cat([cls, patches], dim=1)  # (B, 17, dim)

        z_0 += self._positional_embeddings

        z_l = z_0
        for layer in self._encoder_layers:
            z_l = layer(z_l)

        out = self._normalize(z_l)

        # Return the final CLS representation of shape (B, dim).
        return out[:, 0]
        # raise NotImplementedError("Implement TinyViT.forward")


# <<< CELL: hw4-13


# ---------------------------------------------------------------------------
# Matched Training Harness
# ---------------------------------------------------------------------------
def train_encoder(method, head_factory, step_fn, initial_encoder, base_x, base_y):
    if method not in ("supervised", "self_supervised"):
        raise ValueError("Unknown training method.")

    seed_everything(SEED + 1)
    encoder = copy.deepcopy(initial_encoder).to(device)
    head = head_factory().to(device)
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(head.parameters()),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )
    rng = np.random.default_rng(SEED + 2)

    # Use common data order and augmentation seeds in both experiments.
    seed_everything(SEED + 3)
    history = []
    for epoch in range(1, EPOCHS + 1):
        encoder.train()
        head.train()
        lr = LR * (
                0.1 + 0.9 * (0.5 + 0.5 * math.cos(math.pi * (epoch - 1) / EPOCHS))
        )
        for group in optimizer.param_groups:
            group["lr"] = lr

        permutation = rng.permutation(len(base_x))
        total_loss, n_views, total_correct = 0.0, 0, 0
        start = time.perf_counter()

        for start_idx in range(0, len(base_x), BATCH_SIZE):
            ids = permutation[start_idx: start_idx + BATCH_SIZE]
            if len(ids) < 2:
                continue

            batch = base_x[ids].to(device).float() / 255.0
            view1, view2 = augment(batch), augment(batch)

            if method == "supervised":
                labels = base_y[ids].to(device)
                loss_value, n_correct = step_fn(
                    encoder, head, optimizer, view1, view2, labels
                )
                total_correct += n_correct
            else:
                # No labels are passed into the self-supervised step.
                loss_value = step_fn(encoder, head, optimizer, view1, view2)

            if not np.isfinite(loss_value):
                raise FloatingPointError("Non-finite training loss.")

            n = 2 * len(ids)
            total_loss += float(loss_value) * n
            n_views += n

        if device.type == "cuda":
            torch.cuda.synchronize()
        entry = {
            "method": method,
            "epoch": epoch,
            "loss": total_loss / n_views,
            "train_accuracy": (
                total_correct / n_views if method == "supervised" else None
            ),
            "seconds": time.perf_counter() - start,
            "image_views": n_views,
        }
        history.append(entry)
        log = f"{METHOD_NAMES[method]} | Epoch {epoch:02d}/{EPOCHS} | Loss {entry['loss']:.4f}"
        if entry["train_accuracy"] is not None:
            log += f" | Training accuracy {100 * entry['train_accuracy']:.2f}%"
        print(log + f" | {entry['seconds']:.1f}s")

    return encoder.cpu().eval(), history


# ---------------------------------------------------------------------------
# Supervised Representation Learning (TODO)
# ---------------------------------------------------------------------------
# #### Supervised Representation Learning
#
# The supervised model associates an image representation $h=f_\theta(x)$ with scores
# for the $C=60$ base classes through a linear classification head:
#
# $$a=Wh+b,\qquad W\in\mathbb{R}^{C\times d},\quad b\in\mathbb{R}^C.$$
#
# For a label $y\in\{0,\ldots,C-1\}$, the cross-entropy loss is
#
# $$\ell(a,y)=-\log\frac{\exp(a_y)}{\sum_{c=0}^{C-1}\exp(a_c)}.$$
#
# Both augmented views inherit the class label of their original image. Thus, for a batch of $B$ images, the training objective is
#
# $$\mathcal{L}_{\mathrm{sup}}=\frac{1}{2B}\sum_{i=1}^{B}\sum_{v=1}^{2}\ell\bigl(Wf_\theta(x_i^{(v)})+b,\,y_i\bigr).$$
#
# Implement the linear classification head and a single optimization step in the cell below.
# Concatenate the views in the order $[X^{(1)};X^{(2)}]$ and align the labels accordingly.
# Compute the loss using raw logits and `F.cross_entropy`, update the encoder and head jointly, and clip their joint
# gradient norm to 5.0. Return the scalar loss and the number of correctly classified views.
#
# Train the supervised encoder by running the subsequent cell.
# >>> CELL: hw4-18 (Supervised head & step)
# TODO: Implement supervised classification head and optimization step
def make_supervised_head():

    # Return a classification head: (B, EMBED_DIM) -> (B, 60).
    return nn.Linear(EMBED_DIM, 60)


def supervised_step(encoder, head, optimizer, view1, view2, labels):
    # view1/view2: (B, 3, 32, 32); labels: (B,)
    # Concatenate the views in the order $[X^{(1)};X^{(2)}]$ and align the labels accordingly.
    views = torch.cat((view1, view2), dim=0).to(device).float()
    labels = torch.cat((labels, labels), dim=0).to(device)

    encoder.train()
    head.train()

    embds = encoder(views)
    logits = head(embds)

    # Compute the loss using raw logits and `F.cross_entropy`,
    loss = F.cross_entropy(logits, labels)
    preds = torch.argmax(logits, dim=1)

    n_correct = sum(labels == preds)

    # update the encoder and head jointly,
    optimizer.zero_grad()

    loss.backward()

    # and clip their joint gradient norm to 5.0.
    nn.utils.clip_grad_norm_(head.parameters(), 5)
    nn.utils.clip_grad_norm_(encoder.parameters(), 5)

    optimizer.step()

    # Return the scalar loss and the number of correctly classified views.
    # Return (loss_value: float, n_correct: int) across both views.
    return loss.item(), n_correct


# <<< CELL: hw4-18


# ---------------------------------------------------------------------------
# Self-Supervised Representation Learning (TODO)
# ---------------------------------------------------------------------------
# #### Self-Supervised Representation Learning
#
# In the absence of class annotations, the relation between views of the same image can provide a supervisory signal. We adopt an instance-level contrastive objective, inspired by SimCLR, which encourages representations of augmented views of the same image to be similar relative to representations of other images.
#
# ##### Projection Head
#
# A projection head $g_\phi:\mathbb{R}^d\to\mathbb{R}^d$ maps the encoder representation $h=f_\theta(x)$ into a separate embedding space in which the contrastive objective is defined:
#
# $$z=g_\phi(h),\qquad g_\phi(h)=W_2\operatorname{GELU}\bigl(\operatorname{BN}(W_1h+b_1)\bigr)+b_2.$$
#
# Implement the MLP using a hidden dimension of 128 and an output dimension of 64. The projection head is discarded after training; downstream evaluation uses $f_\theta(x)$ rather than $g_\phi(f_\theta(x))$.
# >>> CELL: hw4-21 (Projection head)
# TODO: Implement the projection head
def make_projection_head():
    # Return an nn.Module mapping encoder features to projected embeddings.
    return ProjectionHead(128,64)

class ProjectionHead(nn.Module):
    def __init__(self, hidden_dim, out_dim, in_dim=EMBED_DIM):
        super(ProjectionHead, self).__init__()

        self.layers = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.layers(x)

# <<< CELL: hw4-21


# ##### Contrastive Learning Objective
#
# For a mini-batch of $B$ distinct images, let $z_i^{(1)}$ and $z_i^{(2)}$ denote the projected embeddings of their two
# respective views. Concatenate them as
#
# $$ Z=[z^{(1)}_1;\ldots;z^{(1)}_B;z^{(2)}_1;\ldots;z^{(2)}_B]. $$
#
# For each anchor $z_i$, the corresponding view of the same image, indexed by $p(i)$, forms a positive pair.
# The remaining $2B-2$ embeddings are negatives, irrespective of their semantic class.
# Using zero-based indexing, for $B=3$:
#
# | Anchor index | 0 | 1 | 2 | 3 | 4 | 5 |
# | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
# | Positive index | 3 | 4 | 5 | 0 | 1 | 2 |
#
# Let $s_{ij}$ denote the cosine similarity between embeddings:
#
# $$s_{ij}=\frac{z_i^\top z_j}{\|z_i\|_2\|z_j\|_2}.$$
#
# The normalized temperature-scaled cross-entropy objective (NT-Xent) over all $2B$ anchors is
#
# $$\mathcal{L}_{\mathrm{SSL}}=-\frac{1}{2B}\sum_{i=1}^{2B}\log\frac{\exp(s_{i,p(i)}/\tau)}{\sum_{j\ne i}\exp(s_{ij}/\tau)},$$
#
# where $\tau>0$ is the temperature. Note that the denominator includes the positive partner, but excludes the anchor itself.
#
# Implement NT-Xent using the full pairwise similarity matrix, with $\tau=0.2$. The implementation should be differentiable,
# numerically stable, and valid for any batch size $B\ge 2$. Avoid explicit loops over pairs and do not access class labels.
# >>> CELL: hw4-23 (NT-Xent loss)
# TODO: Implement NT-Xent contrastive loss
def nt_xent(z1, z2, temperature=TEMPERATURE):

    B, D = z1.shape

    # z1, z2: (B, D) projected embeddings for the two views.
    z = torch.cat([z1, z2], dim=0).to(device).float()   # (2B, D)
    z = F.normalize(z, dim=1)  # each row now has ||z_i||_2 == 1

    sim = z @ z.T  # shape: (2B, 2B), where sim[i, j] = s_ij since each row is already unit-norm
    logits = sim / temperature

    # mask out diagonal
    logits = logits.masked_fill(torch.eye(2 * B, device=z.device, dtype=torch.bool), float("-inf"))

    #Set the target positive index for each row pair with corresponding rows.
    targets = (torch.arange(2 * B, device=z.device) + B) % (2 * B)

    # Return a scalar, differentiable loss tensor.
    return F.cross_entropy(logits, targets)

# <<< CELL: hw4-23


# ##### Training
#
# Given the two batches of augmented images, compute their projected embeddings in the prescribed order and
# minimize $\mathcal{L}_{\mathrm{SSL}}$ with respect to both $\theta$ and $\phi$.
# Implement a single self-supervised optimization step, clip the joint gradient norm to 5.0 and return the scalar loss.
# No class labels are passed to this function.
#
# Run the training cell to obtain the self-supervised encoder. All three encoders are then frozen for downstream evaluation.
# >>> CELL: hw4-26 (Self-supervised step)
# TODO: Implement the self-supervised optimization step
def self_supervised_step(encoder, head, optimizer, view1, view2):
    # view1/view2: (B, 3, 32, 32)

    encoder.train()
    head.train()

    z1 = head(encoder(view1))
    z2 = head(encoder(view2))

    loss = nt_xent(z1, z2)

    optimizer.zero_grad()
    loss.backward()

    nn.utils.clip_grad_norm_(head.parameters(), 5)
    nn.utils.clip_grad_norm_(encoder.parameters(), 5)

    optimizer.step()

    # Return loss_value: float.
    return loss.item()


# <<< CELL: hw4-26


# ---------------------------------------------------------------------------
# Few-Shot Classification & Evaluation
# ---------------------------------------------------------------------------
@torch.inference_mode()
def embed(encoder, x, dev, batch_size=256):
    encoder.eval().to(dev)
    return torch.cat(
        [
            F.normalize(
                encoder(normalize(x[i: i + batch_size].to(dev).float() / 255)),
                dim=1,
            ).cpu()
            for i in range(0, len(x), batch_size)
        ]
    )


def make_episodes(
        support_labels, query_labels, classes, n_episodes, ways, queries, seed
):
    rng = np.random.default_rng(seed)
    episodes = []
    for _ in range(n_episodes):
        selected = rng.choice(classes, ways, replace=False)
        support = np.stack(
            [
                rng.choice(
                    np.flatnonzero(support_labels == c), max(SHOTS), replace=False
                )
                for c in selected
            ]
        )
        query = np.stack(
            [
                rng.choice(
                    np.flatnonzero(query_labels == c), queries, replace=False
                )
                for c in selected
            ]
        )
        episodes.append((selected.tolist(), support, query))
    return episodes


# ### Few-Shot Classification
#
# We now evaluate the learned representations on classes that were not observed during representation learning. An $N$-way $K$-shot episode consists of a labeled support set $\mathcal{S}$ and a disjoint query set $\mathcal{Q}$:
#
# $$
# \mathcal{S}=\{(x_{c,i},c):c\in\{1,\ldots,N\},\ i\in\{1,\ldots,K\}\},
# \qquad |\mathcal{S}|=NK.
# $$
#
# The objective is to classify the query images using only the support examples. In this experiment, $N=5$ and there are 15 query images per class.
#
# #### Prototype-Based Classification
#
# For each image $x$, define its normalized encoder representation
#
# $$z(x)=\frac{f_\theta(x)}{\|f_\theta(x)\|_2}.$$
#
# The prototype of class $c$ is the normalized mean of its support representations:
#
# $$\bar p_c=\frac{1}{K}\sum_{i=1}^{K}z(x_{c,i}),\qquad p_c=\frac{\bar p_c}{\|\bar p_c\|_2}.$$
#
# A query image is classified according to its cosine similarity to the prototypes:
#
# $$\hat y(x)=\arg\max_c z(x)^\top p_c.$$
#
# The representations remain fixed, and no gradient-based optimization is performed on either the support or the query set.
#
# #### Evaluation Protocol
#
# We construct 100 five-way episodes for each held-out split. In every episode, five distinct classes are sampled and 20 support images and 15 query images are selected per class from the official training and test sets, respectively. For $K\in\{1,5,10,20\}$, the first $K$ support images of each class are used. The support sets are therefore nested, and the queries remain fixed as $K$ varies.
#
# The same episodes are used to evaluate all three encoders.
#
# Implement the following functions to construct normalized class prototypes, predict local class indices from query embeddings, and evaluate all episodes for every shot count.
#
# The input to `compute_prototypes` is a tensor of shape $(N,K,d)$ containing normalized support representations grouped by class. The output has shape $(N,d)$. The function `classify_queries` uses these prototypes to assign each query embedding to one of the $N$ local class indices.
#
# The episode sampler returns tuples `(classes, support_ids, query_ids)`, where the two index arrays have shapes $(N,20)$ and $(N,15)$, respectively. The indices refer to the separate support and query feature matrices. For a $K$-shot episode, use the first $K$ indices of each support row, and flatten the query indices in row-major order. Query labels may be used only when computing the accuracy, not when forming predictions.
#
# Return the accuracies as an array of shape $(|\mathrm{SHOTS}|,\text{number of episodes})$ with entries in $[0,1]$.
# >>> CELL: hw4-31 (Prototype classification & fewshot)
# TODO: Implement prototype-based classification and few-shot evaluation
def compute_prototypes(support_features):
    # support_features: (N, K, D)
    # Return normalized class prototypes of shape (N, D).

    raise NotImplementedError("Implement compute_prototypes")


def classify_queries(support_features, query_features):
    # support_features: (N, K, D); query_features: (Q, D)
    # Return the local predicted class indices of shape (Q,).
    raise NotImplementedError("Implement classify_queries")


def fewshot(emb_support, emb_query, episodes, shots=SHOTS):
    # Return a NumPy array of per-episode accuracies in [0, 1].
    # Shape: (len(shots), len(episodes)).
    raise NotImplementedError("Implement fewshot")


# <<< CELL: hw4-31


# ---------------------------------------------------------------------------
# Sanity Checks
# ---------------------------------------------------------------------------
def run_vit_check():
    seed_everything(SEED)
    test_encoder = TinyViT(EMBED_DIM, DEPTH, PATCH_SIZE, NUM_HEADS)
    sample = torch.randn(4, 3, 32, 32)
    sample_features = test_encoder(sample)
    assert sample_features.shape == (4, EMBED_DIM)
    assert torch.isfinite(sample_features).all()
    sample_features.square().sum().backward()
    assert any(
        p.grad is not None
        and torch.isfinite(p.grad).all()
        and p.grad.abs().sum().item() > 0
        for p in test_encoder.parameters()
    )
    print(f"Encoder parameters: {sum(p.numel() for p in test_encoder.parameters()):,}")
    print("ViT shape and gradient checks passed.")


def run_nt_xent_check():
    test_z = torch.eye(4)
    positive_loss = nt_xent(test_z, test_z.clone())
    shuffled_loss = nt_xent(test_z, test_z.roll(1, dims=0))
    assert positive_loss.ndim == 0
    assert torch.isfinite(positive_loss)
    assert positive_loss < shuffled_loss, (
        "Correct pairing should produce a lower loss."
    )

    collapsed = nt_xent(torch.ones_like(test_z), torch.ones_like(test_z))
    assert abs(float(collapsed) - math.log(7)) < 1e-5, "Check the denominator."

    a = torch.randn(3, EMBED_DIM, requires_grad=True)
    b = torch.randn(3, EMBED_DIM, requires_grad=True)
    nt_xent(a, b).backward()
    assert a.grad is not None and b.grad is not None
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()
    print("Contrastive loss checks passed.")


def run_fewshot_check():
    toy_support = torch.eye(5).repeat_interleave(20, dim=0)
    toy_query = torch.eye(5).repeat_interleave(15, dim=0)
    toy_episodes = make_episodes(
        np.repeat(np.arange(5), 20),
        np.repeat(np.arange(5), 15),
        list(range(5)),
        3,
        5,
        15,
        0,
    )
    toy_proto = compute_prototypes(torch.eye(5).unsqueeze(1).expand(-1, 3, -1))
    assert toy_proto.shape == (5, 5)
    assert torch.allclose(toy_proto.norm(dim=1), torch.ones(5), atol=1e-6)
    toy_scores = fewshot(toy_support, toy_query, toy_episodes, SHOTS)
    assert toy_scores.shape == (len(SHOTS), 3)
    assert np.allclose(toy_scores, 1.0)
    print("Few-shot evaluation check passed.")


# ---------------------------------------------------------------------------
# Plotting & Reporting Helpers
# ---------------------------------------------------------------------------
def print_fewshot_table(name, scores):
    print(f"\n{name} classes — Mean accuracy ± episode SD (%)")
    print(f"{'Shots':<8}" + "".join(f"{METHOD_NAMES[m]:>22}" for m in METHODS))
    for j, k in enumerate(SHOTS):
        row = f"{k:<8}"
        for m in METHODS:
            a = scores[m][j]
            row += f"{100 * a.mean():.2f} ± {100 * a.std(ddof=1):.2f}".rjust(22)
        print(row)


def plot_augmented_views(base_x, show=True):
    seed_everything(SEED)
    sample_ids = np.random.default_rng(SEED).choice(
        len(base_x), size=5, replace=False
    )
    original = base_x[sample_ids].float() / 255.0
    view_1 = augment(original)
    view_2 = augment(original)

    fig, axes = plt.subplots(3, 5, figsize=(10, 6))
    for row, batch in enumerate(
            [original, view_1 * 0.25 + 0.5, view_2 * 0.25 + 0.5]
    ):
        for col, img in enumerate(batch):
            axes[row, col].imshow(img.permute(1, 2, 0).clamp(0, 1))
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
        axes[row, 0].set_ylabel(["Original", "View 1", "View 2"][row])
    plt.tight_layout()
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_results(
        supervised_history,
        self_supervised_history,
        validation_scores,
        novel_scores,
        novel_classes,
        novel_features,
        novel_query_labels,
        novel_query_images,
        episode_maps,
        class_names,
        show=True,
):
    # Learning curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, history, title in zip(
            axes,
            [supervised_history, self_supervised_history],
            ["Supervised", "Self-supervised"],
    ):
        ax.plot(
            [h["epoch"] for h in history],
            [h["loss"] for h in history],
            marker="o",
        )
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training loss")
        ax.grid(alpha=0.25)
    plt.tight_layout()
    if show:
        plt.show()
    else:
        plt.close(fig)

    # Few-shot accuracy curves
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    colors = {
        "random": "#747b89",
        "supervised": "#245da7",
        "self_supervised": "#12936f",
    }
    for ax, name, scores in zip(
            axes, ["Validation", "Novel"], [validation_scores, novel_scores]
    ):
        for m in METHODS:
            ax.plot(
                SHOTS,
                100 * scores[m].mean(axis=1),
                marker="o",
                color=colors[m],
                label=METHOD_NAMES[m],
            )
        ax.axhline(100 / N_WAY, color="gray", linestyle=":", label="Chance")
        ax.set(
            title=f"{name} classes",
            xlabel="Labeled support examples per class",
            xticks=SHOTS,
            ylim=(0, 100),
        )
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean five-way accuracy (%)")
    axes[0].legend()
    plt.tight_layout()
    if show:
        plt.show()
    else:
        plt.close(fig)

    # PCA visualization on five predetermined novel classes
    visual_classes = sorted(novel_classes)[:5]
    visual_ids = np.concatenate(
        [np.flatnonzero(novel_query_labels == c)[:100] for c in visual_classes]
    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    for ax, method in zip(axes, METHODS):
        points = PCA(n_components=2).fit_transform(
            novel_features[method][visual_ids]
        )
        for c in visual_classes:
            mask = novel_query_labels[visual_ids] == c
            ax.scatter(
                points[mask, 0],
                points[mask, 1],
                s=12,
                alpha=0.65,
                label=class_names[c],
            )
        ax.set(title=METHOD_NAMES[method], xlabel="PC1", ylabel="PC2")
    axes[-1].legend(loc="best", fontsize=8)
    plt.tight_layout()
    if show:
        plt.show()
    else:
        plt.close(fig)

    # Few-shot maps: one fixed episode, identical queries at 1 and 20 shots.
    map_shots = (1, 20)
    episode_classes = episode_maps["random"]["classes"]
    palette = plt.get_cmap("tab10")
    fig, axes = plt.subplots(len(map_shots), len(METHODS), figsize=(15, 9))

    for j, method in enumerate(METHODS):
        episode = episode_maps[method]
        support = episode["support"]
        queries = episode["queries"]
        labels = episode["labels"].numpy()
        n_way, max_shot, dim = support.shape
        assert episode["classes"] == episode_classes

        pca = PCA(n_components=2).fit(
            torch.cat([support.reshape(-1, dim), queries], dim=0).numpy()
        )
        support_xy = pca.transform(
            support.reshape(-1, dim).numpy()
        ).reshape(n_way, max_shot, 2)
        query_xy = pca.transform(queries.numpy())

        projected_prototypes, predictions = {}, {}
        for k in map_shots:
            shot_support = support[:, :k]
            prototypes = compute_prototypes(shot_support)
            projected_prototypes[k] = pca.transform(
                prototypes.detach().numpy()
            )
            predictions[k] = (
                classify_queries(shot_support, queries).detach().numpy()
            )

        all_xy = np.concatenate(
            [
                support_xy.reshape(-1, 2),
                query_xy,
                *[projected_prototypes[k] for k in map_shots],
            ],
            axis=0,
        )
        lo, hi = all_xy.min(axis=0), all_xy.max(axis=0)
        pad = np.maximum(0.08 * (hi - lo), 1e-4)
        variance = 100 * pca.explained_variance_ratio_.sum()

        for i, k in enumerate(map_shots):
            ax = axes[i, j]
            pred = predictions[k]
            acc = float(np.mean(pred == labels))
            k_idx = SHOTS.index(k)
            assert np.isclose(acc, novel_scores[method][k_idx, 0])

            for c in range(n_way):
                color = palette(c)
                right = (labels == c) & (pred == labels)
                wrong = (labels == c) & (pred != labels)
                ax.scatter(
                    query_xy[right, 0],
                    query_xy[right, 1],
                    s=30,
                    marker="o",
                    facecolors="none",
                    edgecolors=[color],
                    linewidths=0.8,
                    alpha=0.85,
                )
                ax.scatter(
                    query_xy[wrong, 0],
                    query_xy[wrong, 1],
                    s=35,
                    marker="x",
                    c=[color],
                    linewidths=1.2,
                )
                ax.scatter(
                    support_xy[c, :k, 0],
                    support_xy[c, :k, 1],
                    s=42,
                    marker="^",
                    c=[color],
                    edgecolors="black",
                    linewidths=0.35,
                    alpha=0.9,
                    zorder=3,
                )
                ax.scatter(
                    *projected_prototypes[k][c],
                    s=200,
                    marker="*",
                    c=[color],
                    edgecolors="black",
                    linewidths=0.8,
                    zorder=4,
                )

            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
            ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            ax.set_title(
                f"{METHOD_NAMES[method]} | {k}-shot | {100 * acc:.1f}% accuracy"
                + (
                    f"\nPCA variance explained: {variance:.1f}%"
                    if i == 0
                    else ""
                ),
                fontsize=11,
            )
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.grid(alpha=0.15)

    class_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=palette(c),
            markeredgecolor=palette(c),
            markersize=8,
            label=class_names[cls],
        )
        for c, cls in enumerate(episode_classes)
    ]
    marker_handles = [
        Line2D(
            [0],
            [0],
            marker="^",
            color="none",
            markerfacecolor="gray",
            markeredgecolor="black",
            markersize=8,
            label="Support",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor="gray",
            markeredgecolor="black",
            markersize=12,
            label="Prototype",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="none",
            markeredgecolor="gray",
            markersize=7,
            label="Correct query",
        ),
        Line2D(
            [0],
            [0],
            marker="x",
            color="none",
            markeredgecolor="gray",
            markersize=7,
            label="Incorrect query",
        ),
    ]
    fig.suptitle(
        "Five-way few-shot classification on a fixed novel episode",
        fontsize=15,
        y=0.99,
    )
    fig.legend(
        handles=class_handles,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        frameon=False,
    )
    fig.legend(
        handles=marker_handles,
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.07,
        right=0.98,
        top=0.86,
        bottom=0.11,
        wspace=0.32,
        hspace=0.37,
    )
    if show:
        plt.show()
    else:
        plt.close(fig)

    # Compare nearest-neighbor retrieval across encoders
    for c in visual_classes[:2]:
        q = int(np.flatnonzero(novel_query_labels == c)[0])
        fig, axes = plt.subplots(3, 6, figsize=(11, 5.7))
        for i, method in enumerate(METHODS):
            feats = novel_features[method]
            similarities = feats @ feats[q]
            similarities[q] = -np.inf
            neighbors = np.argsort(-similarities)[:5]
            for j, idx in enumerate([q, *neighbors]):
                ax = axes[i, j]
                ax.imshow(novel_query_images[idx])
                label = class_names[novel_query_labels[idx]]
                ax.set_title(
                    ("Query\n" if j == 0 else f"{similarities[idx]:.2f}\n")
                    + label,
                    fontsize=9,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(METHOD_NAMES[method])
        plt.tight_layout()
        if show:
            plt.show()
        else:
            plt.close(fig)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Run DL-HW4 Question 1 (Supervised vs Self-Supervised ViT)."
    )
    parser.add_argument(
        "--checks-only",
        action="store_true",
        help="Run fast sanity checks only (no training or plotting).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Run training and evaluation without displaying matplotlib windows.",
    )
    args = parser.parse_args()

    seed_everything(SEED)
    print("Device:", device)

    if args.checks_only:
        run_vit_check()
        run_nt_xent_check()
        run_fewshot_check()
        return

    maybe_download_parquet_mirror()
    (
        train_images,
        train_labels,
        test_images,
        test_labels,
        coarse_labels,
        class_names,
    ) = load_cifar(str(DATA_ROOT))
    base_classes, validation_classes, novel_classes = class_split(
        train_labels, coarse_labels, SPLIT_SEED
    )
    base_ids = base_indices(
        train_labels, base_classes, IMAGES_PER_BASE_CLASS, SEED
    )

    base_mapping = {class_id: i for i, class_id in enumerate(base_classes)}
    base_x = to_images(train_images[base_ids])
    base_y = torch.tensor(
        [base_mapping[c] for c in train_labels[base_ids]], dtype=torch.long
    )

    assert set(train_labels[base_ids]) == set(base_classes)
    assert set(base_classes).isdisjoint(validation_classes + novel_classes)
    assert set(validation_classes).isdisjoint(novel_classes)

    for name, class_ids in [
        ("Base", base_classes),
        ("Validation", validation_classes),
        ("Novel", novel_classes),
    ]:
        print(f"{name}: {len(class_ids)} classes")
        print(", ".join(class_names[c] for c in class_ids), "\n")
    print(f"Base training data: {len(base_x):,} images")

    if not args.no_plots:
        plot_augmented_views(base_x, show=True)

    run_vit_check()

    # Reset the seed so that the three encoders start from the same weights.
    seed_everything(SEED)
    initial_encoder = TinyViT(EMBED_DIM, DEPTH, PATCH_SIZE, NUM_HEADS)
    random_encoder = copy.deepcopy(initial_encoder).eval()

    supervised_encoder, supervised_history = train_encoder(
        "supervised",
        make_supervised_head,
        supervised_step,
        initial_encoder,
        base_x,
        base_y,
    )

    run_nt_xent_check()

    self_supervised_encoder, self_supervised_history = train_encoder(
        "self_supervised",
        make_projection_head,
        self_supervised_step,
        initial_encoder,
        base_x,
        base_y,
    )

    encoders = {
        "random": random_encoder,
        "supervised": supervised_encoder,
        "self_supervised": self_supervised_encoder,
    }
    for encoder in encoders.values():
        encoder.eval()
        encoder.requires_grad_(False)

    run_fewshot_check()

    def evaluate_split(classes, split):
        support_ids = np.flatnonzero(np.isin(train_labels, classes))
        query_ids = np.flatnonzero(np.isin(test_labels, classes))
        support_x = to_images(train_images[support_ids])
        query_x = to_images(test_images[query_ids])
        support_y = train_labels[support_ids]
        query_y = test_labels[query_ids]

        episodes = make_episodes(
            support_y,
            query_y,
            classes,
            N_EPISODES,
            N_WAY,
            N_QUERY,
            SPLIT_SEED + (1 if split == "validation" else 2),
        )
        scores, features, episode_maps = {}, {}, {}

        for method, encoder in encoders.items():
            es = embed(encoder, support_x, device)
            eq = embed(encoder, query_x, device)
            values = fewshot(es, eq, episodes, SHOTS)
            assert values.shape == (len(SHOTS), N_EPISODES)
            assert (
                    np.isfinite(values).all()
                    and ((values >= 0) & (values <= 1)).all()
            )
            scores[method] = values
            features[method] = eq.numpy()
            if split == "novel":
                cls, sids, qids = episodes[0]
                episode_maps[method] = {
                    "classes": cls,
                    "support": es[sids],
                    "queries": eq[qids.flatten()],
                    "labels": torch.arange(len(cls)).repeat_interleave(
                        qids.shape[1]
                    ),
                }
            encoder.cpu()

        return (
            scores,
            features,
            query_y,
            test_images[query_ids],
            episode_maps,
        )

    validation_scores, _, _, _, _ = evaluate_split(
        validation_classes, "validation"
    )
    (
        novel_scores,
        novel_features,
        novel_query_labels,
        novel_query_images,
        episode_maps,
    ) = evaluate_split(novel_classes, "novel")

    print_fewshot_table("Validation", validation_scores)
    print_fewshot_table("Novel", novel_scores)

    plot_results(
        supervised_history,
        self_supervised_history,
        validation_scores,
        novel_scores,
        novel_classes,
        novel_features,
        novel_query_labels,
        novel_query_images,
        episode_maps,
        class_names,
        show=not args.no_plots,
    )


if __name__ == "__main__":
    main()
