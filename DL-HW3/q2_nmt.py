"""Question 2 — Neural Machine Translation with Sequence-to-Sequence Models.

Edit and debug this file directly in your IDE.
When ready, run `sync_to_notebook.py` to sync marked `# >>> CELL: ...` blocks
back into the matching cells of `DL-HW3.ipynb`.
"""

import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.nn import CrossEntropyLoss
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm

USE_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if USE_CUDA else "cpu")
print('Device:', device)

# ---------------------------------------------------------------------------
# Tokenization & Vocabulary
# ---------------------------------------------------------------------------
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"

SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]

# Populated in prepare_data() for collate_fn
pt_vocab = None
en_vocab = None


def tokenize(sentence: str):
    return sentence.strip().split()


class Vocabulary:
    def __init__(self, sentences, min_freq=2):
        """
        sentences: list of raw text sentences
        min_freq : minimum frequency for a word to be included
        """
        counter = Counter()
        for sent in sentences:
            counter.update(tokenize(sent))

        # Initialize vocab with special tokens
        self.itos = list(SPECIAL_TOKENS)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

        # Add frequent words
        for word, freq in counter.items():
            if freq >= min_freq and word not in self.stoi:
                self.stoi[word] = len(self.itos)
                self.itos.append(word)

    def encode(self, sentence, add_bos=False, add_eos=False):
        tokens = tokenize(sentence)
        ids = [self.stoi.get(tok, self.stoi[UNK_TOKEN]) for tok in tokens]

        if add_bos:
            ids = [self.stoi[BOS_TOKEN]] + ids
        if add_eos:
            ids = ids + [self.stoi[EOS_TOKEN]]

        return ids

    def decode(self, ids):
        words = []
        for idx in ids:
            word = self.itos[idx]
            if word in {BOS_TOKEN, PAD_TOKEN}:
                continue
            if word == EOS_TOKEN:
                break
            words.append(word)
        return " ".join(words)

    def __len__(self):
        return len(self.itos)


# ---------------------------------------------------------------------------
# Dataset & Length-Aware Batching (Bucketing)
# ---------------------------------------------------------------------------
class TranslationDataset(Dataset):
    def __init__(self, src_sentences, tgt_sentences, src_vocab, tgt_vocab):
        assert len(src_sentences) == len(tgt_sentences)
        self.src = src_sentences
        self.tgt = tgt_sentences
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab

    def __len__(self):
        return len(self.src)

    def __getitem__(self, idx):
        src_ids = self.src_vocab.encode(self.src[idx])
        tgt_ids = self.tgt_vocab.encode(self.tgt[idx], add_bos=True, add_eos=True)
        return src_ids, tgt_ids


def collate_fn(batch):
    src_batch, tgt_batch = zip(*batch)

    src_lens = torch.tensor([len(x) for x in src_batch], dtype=torch.long)
    tgt_lens = torch.tensor([len(x) for x in tgt_batch], dtype=torch.long)

    src_pad = pad_sequence(
        [torch.tensor(x, dtype=torch.long) for x in src_batch],
        batch_first=True,
        padding_value=pt_vocab.stoi[PAD_TOKEN],
    )
    tgt_pad = pad_sequence(
        [torch.tensor(x, dtype=torch.long) for x in tgt_batch],
        batch_first=True,
        padding_value=en_vocab.stoi[PAD_TOKEN],
    )

    return src_pad, src_lens, tgt_pad, tgt_lens


class BucketBatchSampler(Sampler):
    def __init__(
        self,
        lengths,
        batch_size,
        bucket_size=2048,
        shuffle=True,
        drop_last=False,
    ):
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.bucket_size = bucket_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.indices = np.arange(len(self.lengths))

    def __iter__(self):
        idxs = self.indices.copy()
        if self.shuffle:
            np.random.shuffle(idxs)

        for i in range(0, len(idxs), self.bucket_size):
            bucket = idxs[i:i + self.bucket_size]
            bucket = bucket[np.argsort(self.lengths[bucket])]

            for j in range(0, len(bucket), self.batch_size):
                batch = bucket[j:j + self.batch_size]
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                yield batch.tolist()

    def __len__(self):
        n = len(self.indices) // self.batch_size
        if not self.drop_last and len(self.indices) % self.batch_size != 0:
            n += 1
        return n


# ---------------------------------------------------------------------------
# Model Architecture (synced to DL-HW3.ipynb)
# ---------------------------------------------------------------------------
# >>> CELL: vTyAkF0jo-Ue (EncoderBiLSTM)
class EncoderBiLSTM(nn.Module):
    """
    The encoder, reads a Portuguese source sentence and produces contextual hidden
    representations for each source token.
    """

    def __init__(self, src_vocab_size, emb_dim, hidden_dim, pad_idx, dropout=0.1):
        # TODO: Implement

        super().__init__()

        """layers:"""

        """Source embedding:
        An embedding layer that maps token indices to vectors:
         * input: (B, T_src) integer token ids
         * output: (B, T_src, E) embeddings
        Make sure the <pad> token uses padding_idx so it does not get trained as a
        normal token."""
        self._embedding = nn.Embedding(src_vocab_size, emb_dim, padding_idx=pad_idx)

        # Bidirectional LSTM: A 1-layer bidirectional LSTM that processes the
        # embedded sequence.
        self._lstm = nn.LSTM(emb_dim, hidden_dim, bidirectional=True, batch_first=True)

        """Dropout:
        Apply dropout to embeddings (and/or to the LSTM outputs) for regularization."""
        self._dropout = nn.Dropout(p=dropout)

    def forward(self, src_pad, src_lens):
        """
        Forward input:
            src_pad: padded source batch of shape (B, T_src)
            src_lens: true lengths of shape (B,)
        """

        # TODO: Implement
        embedded_input = self._dropout(self._embedding(src_pad))

        # Use packed sequences (with src_lens) so the LSTM does not waste computation
        # on padding.
        packed_sequence = pack_padded_sequence(
            embedded_input,
            src_lens.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        # It should output encoder hidden states:
        # enc_hiddens: (B, T_src, 2H) (because bidirectional)
        packed_outputs, (h_n, c_n) = self._lstm(packed_sequence)

        # return back to a single tensor format
        enc_hiddens, _ = pad_packed_sequence(packed_outputs, batch_first=True)
        enc_hiddens = self._dropout(enc_hiddens)

        """Forward output:
        enc_hiddens: (B, T_src, 2H)
        raw final states (h_n, c_n) from the BiLSTM:
        each of shape (2, B, H) (forward + backward)
        """

        return enc_hiddens, (h_n, c_n)


# <<< CELL: vTyAkF0jo-Ue


# >>> CELL: ULxOg2cHujEy (DotProductAttention)
class DotProductAttention(nn.Module):
    """
    In this part, we implement the attention mechanism that connects the decoder to the
    encoder.
    """

    def __init__(self, hidden_dim):
        # TODO: Implement
        super().__init__()
        self._proj = nn.Linear(hidden_dim * 2, hidden_dim)

    def forward(self, dec_h, enc_hiddens, src_lens):
        # TODO: Implement
        """At each decoding timestep, the decoder has a hidden state h_t of shape (B,
        H).
        The encoder produced a sequence of hidden states enc_hiddens of shape (B,
        T_src, 2H).
        """

        # vectorizing it to speed things up
        single_step = dec_h.dim() == 2
        if single_step:
            dec_h = dec_h.unsqueeze(1)  # (B, 1, H)

        # Because the encoder states have dimension 2H while the decoder state has
        # dimension H, we first project encoder states to dimension H so that the dot
        # product is well-defined.
        enc_hiddens_proj = self._proj(enc_hiddens)  # (B, S, N)

        # 2. All T x S dot products in one bmm: (B, T, H) @ (B, H, S) -> (B, T, S)
        scores = torch.bmm(dec_h, enc_hiddens_proj.transpose(1, 2))

        # Padding positions in the source should not receive attention, so we apply a
        # mask based on src_lens.
        S = enc_hiddens.size(1)  # since enc_hiddens has shape (B, T_src, 2H)
        mask = (
            torch.arange(S, device=enc_hiddens.device).unsqueeze(0)
            >= src_lens.to(enc_hiddens.device).unsqueeze(1)
        )  # (B, S)
        scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))

        # normalize these scores with a softmax to obtain attention weights over the
        # source positions
        attn = F.softmax(scores, dim=-1)

        # compute a context vector as a weighted sum of encoder states.
        contexts = torch.bmm(attn, enc_hiddens)  # (B, T, 2H)

        return contexts.squeeze(1) if single_step else contexts  # (B, T, 2H) or (B, 2H)


# <<< CELL: ULxOg2cHujEy


# >>> CELL: wG5tH0Wn6fLG (DecoderInit)
"""
Before decoding begins, the decoder must be provided with an initial hidden state and
initial cell state. Our encoder is a bidirectional LSTM, so its final states come from
two directions (forward and backward). The decoder, however, is a unidirectional LSTM
and therefore expects a single initial hidden/cell state.
"""


class DecoderInit(nn.Module):
    """
    Projects final BiLSTM encoder states -> initial UniLSTM decoder states.

    Input:
      h_n, c_n: (2, B, H)  (forward + backward)
    Output:
      h0_dec, c0_dec: (B, H)
    """

    def __init__(self, hidden_dim):
        # TODO: Implement
        super().__init__()

        self._h_proj = nn.Linear(2 * hidden_dim, hidden_dim)
        self._c_proj = nn.Linear(2 * hidden_dim, hidden_dim)

    def forward(self, h_n, c_n):
        # TODO: Implement
        # the encoder’s final forward and backward states

        # Concatenates them into a (B, 2H) vector
        h_cat = torch.cat([h_n[0], h_n[1]], dim=1)  # (B, 2H)
        c_cat = torch.cat([c_n[0], c_n[1]], dim=1)  # (B, 2H)

        # Projects them to (B, H) to obtain the decoder’s initial hidden and cell states
        h0_dec = self._h_proj(h_cat)  # (B, H)  (optionally wrapped in torch.tanh)
        c0_dec = self._c_proj(c_cat)  # (B, H)

        return h0_dec, c0_dec


# <<< CELL: wG5tH0Wn6fLG


# >>> CELL: Fty4zSN4uuZ_ (Decoder)
"""
During training we use teacher forcing:
 - the decoder input at time t is the ground-truth target token at time t
 - the model predicts the token at time t+1
 
Before decoding begins, the decoder must be provided with an initial hidden state and
initial cell state.
"""


class Decoder(nn.Module):
    """
    the decoder, which generates the English sentence autoregressively.
    """

    def __init__(self, tgt_vocab_size, emb_dim, hidden_dim, pad_idx, dropout=0.1):
        # TODO: Implement
        # TODO: do i need biases for all?!
        # TODO: check number of layers for all!
        super().__init__()

        self.combine = nn.Linear(3 * hidden_dim, hidden_dim)
        self._embedding = nn.Embedding(tgt_vocab_size, emb_dim, padding_idx=pad_idx)
        self._lstm = nn.LSTM(
            emb_dim,
            hidden_dim,
            num_layers=1,
            bidirectional=False,
            batch_first=True,
        )
        self._att = DotProductAttention(hidden_dim)
        self._dropout = nn.Dropout(p=dropout)

    def forward(self, tgt_pad, dec_init_state, enc_hiddens, src_lens):
        """
        tgt_pad:       (B, T_tgt) includes <bos> ... <eos>
        dec_init_state: (h0_dec, c0_dec) each (B, H)
        enc_hiddens:   (B, T_src, 2H)
        src_lens:      (B,)

        returns:
          attn_vecs: (B, T_tgt-1, H)
        """
        # TODO: Implement
        """
        Once initialized, decoding proceeds as follows:
        """
        # Embed the input target tokens (excluding the last token).
        embeddings = self._dropout(self._embedding(tgt_pad[:, :-1]))

        # Run a unidirectional LSTM to update the decoder hidden state at each timestep.
        h0, c0 = dec_init_state
        dec_hiddens, _ = self._lstm(embeddings, (h0.unsqueeze(0), c0.unsqueeze(0)))

        # Use attention to compute a context vector from the encoder hidden states.
        # attn_vecs = []
        # for t in range(dec_hiddens.size(1)):
        #     h_t = dec_hiddens[:, t, :]  # (B, H)
        #     context_t = self._att(h_t, enc_hiddens, src_lens)  # (B, 2H)
        #     combined = torch.cat([h_t, context_t], dim=1)  # (B, 3H)
        #     attn_t = self._dropout(torch.tanh(self.combine(combined)))  # (B, H)
        #     attn_vecs.append(attn_t)

        contexts = self._att(dec_hiddens, enc_hiddens, src_lens)  # (B, T, 2H)
        combined = torch.cat([dec_hiddens, contexts], dim=-1)  # (B, T, 3H)
        attn_vecs = self._dropout(torch.tanh(self.combine(combined)))  # (B, T, H)

        return attn_vecs  # (B, T_tgt - 1, H)


# <<< CELL: Fty4zSN4uuZ_


# >>> CELL: HIhXEk-Tu2Tt (OutputProjection)

class OutputProjection(nn.Module):
    """
    apply a learned linear transformation that maps:
    - from hidden dimension H
    - to target vocabulary size |V_tgt|
    This produces logits (unnormalized scores) of shape (B, T_tgt-1, |V_tgt|).
    """

    def __init__(self, hidden_dim, tgt_vocab_size):
        super().__init__()
        # TODO: Implement

        self._proj = nn.Linear(hidden_dim, tgt_vocab_size)

    def forward(self, attn_vecs):
        """
        attn_vecs: (B, T, H)
        returns:
          logits: (B, T, |V_tgt|)
        """

        return self._proj(attn_vecs)


# <<< CELL: HIhXEk-Tu2Tt


# >>> CELL: yRaWbKbswAiw (Seq2SeqNMT)
class Seq2SeqNMT(nn.Module):
    def __init__(self, encoder, decoder, dec_init, out_proj):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.dec_init = dec_init
        self.out_proj = out_proj

    def forward(self, src_pad, src_lens, tgt_pad):
        # 1. Encode the source sentence using the encoder to obtain encoder hidden
        # states.
        enc_hiddens, (h_n, c_n) = self.encoder(src_pad, src_lens)

        # 2. Use the final encoder states to initialize the decoder's hidden and cell
        # states.
        dec_init_state = self.dec_init(h_n, c_n)

        # 3. Run the decoder with attention over the encoder states.
        attn_vecs = self.decoder(tgt_pad, dec_init_state, enc_hiddens, src_lens)

        # 4. Apply the output projection to map decoder representations to vocabulary
        # logits.
        logits = self.out_proj(attn_vecs)

        # The model’s forward method returns the unnormalized logits for all target
        # positions, which will later be used to compute the training loss.
        return logits


# <<< CELL: yRaWbKbswAiw


# ---------------------------------------------------------------------------
# Data Loading Helper (Hugging Face datasets)
# ---------------------------------------------------------------------------
def hf_to_lists(ds, max_examples=None):
    src, tgt = [], []
    for i, ex in enumerate(ds):
        src.append(ex["translation"]["pt"])
        tgt.append(ex["translation"]["en"])
        if max_examples is not None and i + 1 >= max_examples:
            break
    return src, tgt


def prepare_data(
    max_train=60000,
    max_val=2000,
    max_test=2000,
    batch_size=16,
    verify=True,
):
    # os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    from datasets import load_dataset

    print("Loading datasets...")
    train_ds = load_dataset("Helsinki-NLP/opus-100", "en-pt", split="train")
    val_ds = load_dataset("Helsinki-NLP/opus-100", "en-pt", split="validation")
    test_ds = load_dataset("Helsinki-NLP/opus-100", "en-pt", split="test")

    train_pt, train_en = hf_to_lists(train_ds, max_train)
    val_pt, val_en = hf_to_lists(val_ds, max_val)
    test_pt, test_en = hf_to_lists(test_ds, max_test)

    if verify:
        print(
            f"Loaded splits: train={len(train_pt)}, val={len(val_pt)}, test="
            f"{len(test_pt)}",
        )
        print("\n--- Sample sentence pairs ---")
        for i in range(5):
            print("PT:", train_pt[i])
            print("EN:", train_en[i])
            print("-" * 60)

    global pt_vocab, en_vocab
    pt_vocab = Vocabulary(train_pt, min_freq=2)
    en_vocab = Vocabulary(train_en, min_freq=2)

    if verify:
        print(f"\nVocab sizes: PT={len(pt_vocab)}, EN={len(en_vocab)}")
        pt_example = train_pt[0]
        encoded = pt_vocab.encode(pt_example, add_bos=True, add_eos=True)
        decoded = pt_vocab.decode(encoded)
        print("Original:", pt_example)
        print("Encoded:", encoded[:10], "...")
        print("Decoded:", decoded)

    train_dataset = TranslationDataset(train_pt, train_en, pt_vocab, en_vocab)
    val_dataset = TranslationDataset(val_pt, val_en, pt_vocab, en_vocab)

    train_src_lengths = [len(pt_vocab.encode(s)) for s in train_pt]
    val_src_lengths = [len(pt_vocab.encode(s)) for s in val_pt]

    train_sampler = BucketBatchSampler(
        train_src_lengths,
        batch_size=batch_size,
        bucket_size=2048,
        shuffle=True,
    )

    val_sampler = BucketBatchSampler(
        val_src_lengths,
        batch_size=batch_size,
        bucket_size=2048,
        shuffle=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=val_sampler,
        collate_fn=collate_fn,
    )

    if verify:
        src_pad, src_lens, tgt_pad, tgt_lens = next(iter(train_loader))
        print("\n--- Sample batch ---")
        print("Source batch shape:", src_pad.shape)
        print("Target batch shape:", tgt_pad.shape)
        print("Source lengths (first 5):", src_lens[:5].tolist())
        print("Target lengths (first 5):", tgt_lens[:5].tolist())

    return train_loader, val_loader, (test_pt, test_en)


# ---------------------------------------------------------------------------

# Entry Point — Hit Run / Debug on this file directly!
# ---------------------------------------------------------------------------


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    print('Preparing data...')
    train_loader, val_loader, (test_pt, test_en) = prepare_data(batch_size=64)

    # >>> CELL: anHH0EC7xs0K (Training)
    # TODO: Implement

    EPOCHS = 25
    hidden_size = 256  # 500
    dropout = 0.1
    BATCHS_PER_EPOCH = 64

    clip = 1.0
    learning_rate = 1e-3

    src_vocab_size = len(pt_vocab)
    tgt_vocab_size = len(en_vocab)

    src_pad_idx = pt_vocab.stoi[PAD_TOKEN]
    tgt_pad_idx = en_vocab.stoi[PAD_TOKEN]

    train_losses = []
    val_losses = []

    print('Building encoder and decoder ...')
    # Initialize encoder & decoder models
    encoder = EncoderBiLSTM(
        src_vocab_size,
        hidden_size,
        hidden_size,
        src_pad_idx,
        dropout,
    )
    decoder = Decoder(tgt_vocab_size, hidden_size, hidden_size, tgt_pad_idx, dropout)
    decoder_init = DecoderInit(hidden_size)
    out_proj = OutputProjection(hidden_size, tgt_vocab_size)

    seq2seq_model = Seq2SeqNMT(encoder, decoder, decoder_init, out_proj).to(device)
    optimizer = optim.Adam(seq2seq_model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tgt_pad_idx)

    """
    The model is trained for 25 EPOCHS using the Adam optimizer.
    The training objective is token-level cross-entropy loss, computed over the target
    sequence under teacher forcing. Padding tokens (<pad>) do not correspond to real
    words and are therefore ignored when computing the loss.

    We record:
      * the average training loss per token
      * the average validation loss per token
    Monitoring both quantities allows us to track learning progress and identify
    potential overfitting.

    Finally, we plot the training and validation loss curves as a function of epoch.
    Both curves should appear on the same graph for comparison.
    """

    ckpt_path = "best_nmt.pt"


    if os.path.exists(ckpt_path):
        seq2seq_model = load_nmt_checkpoint(ckpt_path, pt_vocab, en_vocab, device)
    else:
        print("No checkpoint found at '{}'. Running training".format(ckpt_path))
        for epoch in range(EPOCHS):

            print(f"=== EPOCH {epoch + 1} / {EPOCHS} ===")

            train_loss = train_seq2seq(
                train_loader,
                seq2seq_model,
                optimizer,
                loss_fn,
                tgt_pad_idx,
                BATCHS_PER_EPOCH,
                clip,
            )

            train_losses.append(train_loss)

            # After each training epoch, the model is evaluated on a held-out validation
            # set (without updating parameters).
            val_loss = evaluate(seq2seq_model, loss_fn, val_loader, tgt_pad_idx)
            val_losses.append(val_loss)

            # Return average loss per non-pad token
            print(
                f"Epoch {epoch + 1:02d} | train loss: {train_loss:.4f} | val loss: "
                f"{val_loss:.4f}",
            )

        # Plot training and validation loss curves on the same graph
        epochs_range = range(1, EPOCHS + 1)
        plt.figure(figsize=(8, 5))
        plt.plot(epochs_range, train_losses, marker="o", label="Train Loss")
        plt.plot(epochs_range, val_losses, marker="s", label="Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Average Cross-Entropy Loss per Token")
        plt.title("NMT Training vs. Validation Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("q2_loss_curves.png", dpi=150)
        plt.show()

    evaluate_bleu(seq2seq_model, test_pt, test_en)
    # <<< CELL: anHH0EC7xs0K




# >>> CELL: q2_train_eval_fns (Train & Eval Functions)
def load_nmt_checkpoint(ckpt_path, pt_vocab, en_vocab, device):
    """Load a saved Seq2SeqNMT checkpoint and restore its vocabularies."""
    print(f"Loading model from checkpoint '{ckpt_path}'")
    ckpt = torch.load(ckpt_path, map_location=device)

    # 1. Restore the exact vocabularies saved in the checkpoint
    pt_vocab.stoi = ckpt["pt_stoi"]
    pt_vocab.itos = ckpt["pt_itos"]
    en_vocab.stoi = ckpt["en_stoi"]
    en_vocab.itos = ckpt["en_itos"]

    # 2. Rebuild the model with the checkpoint's dimensions
    hidden_size = ckpt["hidden_size"]
    dropout = ckpt["dropout"]
    src_pad_idx = pt_vocab.stoi[PAD_TOKEN]
    tgt_pad_idx = en_vocab.stoi[PAD_TOKEN]

    encoder = EncoderBiLSTM(len(pt_vocab), hidden_size, hidden_size, src_pad_idx, dropout)
    decoder = Decoder(len(en_vocab), hidden_size, hidden_size, tgt_pad_idx, dropout)
    decoder_init = DecoderInit(hidden_size)
    out_proj = OutputProjection(hidden_size, len(en_vocab))

    model = Seq2SeqNMT(encoder, decoder, decoder_init, out_proj).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def train_seq2seq(
    train_loader: DataLoader,
    seq2seq_model: Seq2SeqNMT,
    optimizer: optim.Adam,
    loss_fn,
    tgt_pad_idx,
    batch_size,
    clip,
):

    # Ensure dropout layers are in train mode
    seq2seq_model.train()

    # Move tensors to the correct device
    # input_variable = input_variable.to(device)
    # target_variable = target_variable.to(device)
    # mask = mask.to(device)
    # lengths = lengths.to("cpu")  # required by pack_padded_sequence

    # Initialize variables
    losses = []
    total_loss = 0
    total_tokens = 0

    with tqdm(total=len(train_loader), file=sys.stdout) as pbar:
        for src_pad, src_lens, tgt_pad, tgt_lens in train_loader:

            src_pad, src_lens = src_pad.to(device), src_lens.to(device)
            tgt_pad, tgt_lens = tgt_pad.to(device), tgt_lens.to(device)

            # **Sequence of Operations**
            # Forward pass the input batch through the encoder + decoder.
            logits = seq2seq_model(src_pad, src_lens, tgt_pad)
            targets = tgt_pad[:, 1:]

            # Zero gradients
            optimizer.zero_grad()

            # Compute and accumulate masked loss.
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
            n_tokens = (targets != tgt_pad_idx).sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens

            # TODO: loss.to(device)?!

            # 5. Backpropagate gradients.
            loss.backward()

            # 6. Clip gradients.
            _ = nn.utils.clip_grad_norm_(seq2seq_model.parameters(), clip)

            # 7. Adjust model weights.
            optimizer.step()

            losses.append(loss.item())
            # n_totals += n_total
            pbar.update(1)
            pbar.set_description(f"train loss={losses[-1]:.3f}")

    return total_loss / total_tokens


def evaluate(
    seq2seq_model: Seq2SeqNMT,
    loss_fn: nn.CrossEntropyLoss,
    val_loader: DataLoader,
    tgt_pad_idx,
):
    """
    Evaluate a single input sentence using greedy decoding.
    Out-of-vocabulary words are mapped to UNK_token.
    """

    # Ensure dropout layers are in train mode
    seq2seq_model.eval()

    total_tokens = 0
    total_loss = 0

    with tqdm(total=len(val_loader), desc="Evaluating", file=sys.stdout) as pbar:

        for src_pad, src_lens, tgt_pad, tgt_lens in val_loader:

            src_pad, src_lens, = src_pad.to(device), src_lens.to(device)
            tgt_pad, tgt_lens = tgt_pad.to(device), tgt_lens.to(device)

            with torch.no_grad():
                logits = seq2seq_model(src_pad, src_lens, tgt_pad)
                targets = tgt_pad[:, 1:]
                loss = loss_fn(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1),
                )

            n_tokens = (targets != tgt_pad_idx).sum().item()
            total_loss += loss.item() * n_tokens
            total_tokens += n_tokens

            pbar.update(1)
            pbar.set_description(f"eval loss={loss.item():.3f}")

    return total_loss / total_tokens
# <<< CELL: q2_train_eval_fns


# >>> CELL: q2_nmt_beam_search (NMTBeamSearchDecoder)
class NMTBeamSearchDecoder(nn.Module):
    def __init__(self, model, bos_idx, eos_idx, beam_size=5):
        super().__init__()
        self.model = model
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.beam_size = beam_size

    @torch.no_grad()
    def forward(self, src_tensor, src_lens, enc_hiddens, enc_last, max_length=50):
        self.model.eval()
        h_n, c_n = enc_last
        h0, c0 = self.model.dec_init(h_n, c_n)
        init_state = (h0.unsqueeze(0), c0.unsqueeze(0))

        beams = [([self.bos_idx], [], init_state)]
        completed = []

        for _ in range(max_length):
            candidates = []
            for tokens, scores, state in beams:
                inp = torch.tensor([[tokens[-1]]], device=src_tensor.device, dtype=torch.long)
                emb = self.model.decoder._embedding(inp)                               # (1, 1, E)
                dec_h, next_state = self.model.decoder._lstm(emb, state)               # (1, 1, H)
                ctx = self.model.decoder._att(dec_h, enc_hiddens, src_lens)            # (1, 1, 2H)
                attn_vec = torch.tanh(self.model.decoder.combine(torch.cat([dec_h, ctx], dim=-1)))
                log_probs = F.log_softmax(self.model.out_proj(attn_vec).squeeze(0).squeeze(0), dim=-1)

                top_lp, top_idx = torch.topk(log_probs, self.beam_size)
                for lp, idx in zip(top_lp.tolist(), top_idx.tolist()):
                    candidates.append((tokens + [idx], scores + [lp], next_state))

            if not candidates:
                break

            candidates.sort(key=lambda b: sum(b[1]) / len(b[1]), reverse=True)
            beams = []
            for cand in candidates[:self.beam_size]:
                (completed if cand[0][-1] == self.eos_idx else beams).append(cand)

        best_tokens, best_scores, _ = max(completed or beams, key=lambda b: sum(b[1]) / len(b[1]))
        return best_tokens[1:], best_scores
# <<< CELL: q2_nmt_beam_search


def evaluate_bleu(model, test_pt, test_en, beam_size=4, max_length=64, num_samples=5):
    model.eval()
    hypotheses = []
    references = [test_en]

    searcher = NMTBeamSearchDecoder(
        model,
        en_vocab.stoi[BOS_TOKEN],
        en_vocab.stoi[EOS_TOKEN],
        beam_size=beam_size,
    ).to(device)
    searcher.eval()

    with torch.no_grad():
        for src_pt in tqdm(test_pt, desc="Decoding test set", file=sys.stdout):
            src_ids = pt_vocab.encode(src_pt)
            if not src_ids:
                hypotheses.append("")
                continue

            src_tensor = torch.tensor([src_ids], dtype=torch.long, device=device)  # (1, T_src)
            src_lens = torch.tensor([len(src_ids)], dtype=torch.long)              # (1,)

            enc_hiddens, (h_n, c_n) = model.encoder(src_tensor, src_lens)
            tokens, _ = searcher(src_tensor, src_lens, enc_hiddens, (h_n, c_n), max_length=max_length)
            hypotheses.append(en_vocab.decode(tokens))

    import sacrebleu
    bleu = sacrebleu.corpus_bleu(hypotheses, references)

    print("\n--- Sample Translations ---")
    for i in range(min(num_samples, len(test_pt))):
        print(f"PT : {test_pt[i]}")
        print(f"REF: {test_en[i]}")
        print(f"HYP: {hypotheses[i]}")
        print("-" * 60)

    print(f"\nTest Corpus BLEU: {bleu.score:.2f}")
    return bleu.score


if __name__ == "__main__":
    main()
