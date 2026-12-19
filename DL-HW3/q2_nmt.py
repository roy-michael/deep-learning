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
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm.auto import tqdm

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
    def __init__(self, lengths, batch_size, bucket_size=2048, shuffle=True, drop_last=False):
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
    def __init__(self, src_vocab_size, emb_dim, hidden_dim, pad_idx, dropout=0.1):
        # TODO: Implement
        pass

    def forward(self, src_pad, src_lens):
        # TODO: Implement
        pass
# <<< CELL: vTyAkF0jo-Ue


# >>> CELL: ULxOg2cHujEy (DotProductAttention)
class DotProductAttention(nn.Module):
    def __init__(self, hidden_dim):
        # TODO: Implement
        pass

    def forward(self, dec_h, enc_hiddens, src_lens):
        # TODO: Implement
        pass
# <<< CELL: ULxOg2cHujEy


# >>> CELL: wG5tH0Wn6fLG (DecoderInit)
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
        pass

    def forward(self, h_n, c_n):
        # TODO: Implement
        pass
# <<< CELL: wG5tH0Wn6fLG


# >>> CELL: Fty4zSN4uuZ_ (Decoder)
class Decoder(nn.Module):
    def __init__(self, tgt_vocab_size, emb_dim, hidden_dim, pad_idx, dropout=0.1):
        # TODO: Implement
        pass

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
        pass
# <<< CELL: Fty4zSN4uuZ_


# >>> CELL: HIhXEk-Tu2Tt (OutputProjection)
class OutputProjection(nn.Module):
    def __init__(self, hidden_dim, tgt_vocab_size):
        super().__init__()
        # TODO: Implement

    def forward(self, attn_vecs):
        """
        attn_vecs: (B, T, H)
        returns:
          logits: (B, T, |V_tgt|)
        """
        return self.proj(attn_vecs)
# <<< CELL: HIhXEk-Tu2Tt


# >>> CELL: yRaWbKbswAiw (Seq2SeqNMT)
class Seq2SeqNMT(nn.Module):
    def __init__(self, encoder, decoder, dec_init, out_proj):
        # TODO: Implement
        pass

    def forward(self, src_pad, src_lens, tgt_pad):
        # TODO: Implement
        pass
# <<< CELL: yRaWbKbswAiw


# ---------------------------------------------------------------------------
# Data Loading Helper (TFDS)
# ---------------------------------------------------------------------------
def tfds_to_lists(tfds_mod, ds, max_examples=None):
    src, tgt = [], []
    for i, (s, t) in enumerate(tfds_mod.as_numpy(ds)):
        src.append(s.decode("utf-8"))
        tgt.append(t.decode("utf-8"))
        if max_examples is not None and i + 1 >= max_examples:
            break
    return src, tgt


def prepare_data(max_train=60000, max_val=2000, max_test=2000, batch_size=16):
    import tensorflow_datasets as tfds

    train_ds = tfds.load("ted_hrlr_translate/pt_to_en", split="train", as_supervised=True)
    val_ds = tfds.load("ted_hrlr_translate/pt_to_en", split="validation", as_supervised=True)
    test_ds = tfds.load("ted_hrlr_translate/pt_to_en", split="test", as_supervised=True)

    train_pt, train_en = tfds_to_lists(tfds, train_ds, max_train)
    val_pt, val_en = tfds_to_lists(tfds, val_ds, max_val)
    test_pt, test_en = tfds_to_lists(tfds, test_ds, max_test)

    global pt_vocab, en_vocab
    pt_vocab = Vocabulary(train_pt, min_freq=2)
    en_vocab = Vocabulary(train_en, min_freq=2)

    train_dataset = TranslationDataset(train_pt, train_en, pt_vocab, en_vocab)
    val_dataset = TranslationDataset(val_pt, val_en, pt_vocab, en_vocab)

    train_src_lengths = [len(pt_vocab.encode(s)) for s in train_pt]
    val_src_lengths = [len(pt_vocab.encode(s)) for s in val_pt]

    train_sampler = BucketBatchSampler(train_src_lengths, batch_size=batch_size, bucket_size=2048, shuffle=True)
    val_sampler = BucketBatchSampler(val_src_lengths, batch_size=batch_size, bucket_size=2048, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_sampler=train_sampler, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_sampler=val_sampler, collate_fn=collate_fn)

    return train_loader, val_loader, (test_pt, test_en)


# ---------------------------------------------------------------------------
# Entry Point — Hit Run / Debug on this file directly!
# ---------------------------------------------------------------------------
def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    train_loader, val_loader, (test_pt, test_en) = prepare_data()

    # >>> CELL: anHH0EC7xs0K (Training)
    # TODO: Implement
    # <<< CELL: anHH0EC7xs0K

    # >>> CELL: Bd8Fg-MhmGAB (BLEU Evaluation)
    # TODO: Implement
    # <<< CELL: Bd8Fg-MhmGAB


if __name__ == "__main__":
    main()
