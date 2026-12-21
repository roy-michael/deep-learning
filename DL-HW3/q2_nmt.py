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
from torch import optim
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.optim import Adam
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
            enforce_sorted=False)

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

        # Because the encoder states have dimension 2H while the decoder state has
        # dimension H, we first project encoder states to dimension H so that the dot
        # product is well-defined.
        enc_hiddens_proj = self._proj(enc_hiddens) # (B, S, N)

        scores = torch.bmm(enc_hiddens_proj, dec_h.unsqueeze(2)).squeeze(2)  # (B, S)

        # Padding positions in the source should not receive attention, so we apply a
        # mask based on src_lens.
        S = enc_hiddens.size(1)  # since enc_hiddens has shape (B, T_src, 2H)
        mask = torch.arange(S, device=enc_hiddens.device).unsqueeze(0 ) >= src_lens.unsqueeze(1)  # (B, S)
        scores = scores.masked_fill(mask, float("-inf"))

        # normalize these scores with a softmax to obtain attention weights over the
        # source positions
        attn = F.softmax(scores, dim=-1)

        # compute a context vector as a weighted sum of encoder states.
        return torch.bmm(attn.unsqueeze(1), enc_hiddens).squeeze(1) # (B, 2H)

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
        # TODO: teacher forcing!
        """
        Once initialized, decoding proceeds as follows:
        """
        # Embed the input target tokens (excluding the last token).
        embeddings = self._dropout(self._embedding(tgt_pad[:, -1:]))

        # Run a unidirectional LSTM to update the decoder hidden state at each timestep.
        h0, c0 = dec_init_state
        dec_hiddens, _ = self._lstm(embeddings, (h0.unsqueeze(0), c0.unsqueeze(0)))

        # Use attention to compute a context vector from the encoder hidden states.
        attn_vecs = []
        for t in range(dec_hiddens.size(1)):
            h_t = dec_hiddens[:, t, :]  # (B, H)
            context_t = self._att(h_t, enc_hiddens, src_lens)  # (B, 2H)
            combined = torch.cat([h_t, context_t], dim=1)  # (B, 3H)
            attn_t = self._dropout(torch.tanh(self.combine(combined)))  # (B, H)
            attn_vecs.append(attn_t)

        return torch.stack(attn_vecs, dim=1)  # (B, T_tgt - 1, H)


        context = self._att(enc_hiddens, src_lens)

        # Combine the decoder hidden state and context vector to form an attentional
        # vector that will later be mapped to vocabulary logits.
        lstm_output = outputs.squeeze(0)  # (B, H)
        context = context.squeeze(1)  # (B, H)
        concat_input = torch.cat((lstm_output, context), dim=1)  # (B, 2H)
        concat_output = torch.tanh(self.concat(concat_input))  # (B, H)

        # The decoder returns a sequence of attentional vectors of shape (B, T_tgt-1, H).
        return embeddings, concat_output


# <<< CELL: Fty4zSN4uuZ_


# >>> CELL: HIhXEk-Tu2Tt (OutputProjection)
"""
At each decoding timestep, the decoder produces an attentional vector of shape (B, H). 
This vector is a continuous representation, but the task requires predicting a discrete 
token from the target vocabulary.

We therefore apply a learned linear transformation that maps:
 - from hidden dimension H
 - to target vocabulary size |V_tgt|
This produces logits (unnormalized scores) of shape (B, T_tgt-1, |V_tgt|). During 
training, 
these logits are used with the cross-entropy loss (while ignoring <pad> tokens).
"""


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
        # 5. Combine the decoder state and context vector.
        # gru_output = y.squeeze(0)  # (B, H)
        # context = context.squeeze(1)  # (B, H)
        # concat_input = torch.cat((gru_output, context), dim=1)  # (B, 2H)
        # concat_output = torch.tanh(self.concat(concat_input))  # (B, H)
        #
        # # 6. Predict a probability distribution over the vocabulary.
        # # Predict next word probabilities: (B, output_size)
        # output = F.softmax(self._fc(concat_output), dim=1)
        # return output, h
        return self.proj(attn_vecs)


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
        # 1. Encode the source sentence using the encoder to obtain encoder hidden states.
        enc_hiddens, (h_n, c_n) = self.encoder(src_pad, src_lens)

        # 2. Use the final encoder states to initialize the decoder's hidden and cell states.
        dec_init_state = self.dec_init(h_n, c_n)

        # 3. Run the decoder with attention over the encoder states.
        attn_vecs = self.decoder(tgt_pad, dec_init_state, enc_hiddens, src_lens)

        # 4. Apply the output projection to map decoder representations to vocabulary logits.
        logits = self.out_proj(attn_vecs)
        return logits
        logits = self.out_proj(y)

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
def train(
    train_loader,
    encoder: EncoderBiLSTM,
    encoder_optimizer: Adam,
    decoder: Decoder,
    decoder_init: DecoderInit,
    decoder_optimizer: Adam,
    batch_size,
    clip,
    teacher_forcing_ratio,
):

    # Ensure dropout layers are in train mode
    encoder.train()
    decoder.train()

    # Zero gradients
    encoder_optimizer.zero_grad()
    decoder_optimizer.zero_grad()

    # Move tensors to the correct device
    # input_variable = input_variable.to(device)
    # target_variable = target_variable.to(device)
    # mask = mask.to(device)
    # lengths = lengths.to("cpu")  # required by pack_padded_sequence

    # Initialize variables
    loss = 0
    print_losses = []
    n_totals = 0

    # **Sequence of Operations**
    for src_pad, src_lens, tgt_pad, tgt_lens in train_loader:

        # 1. Forward pass the input batch through the encoder.
        enc_hiddens, (h_n, c_n) = encoder(src_pad, src_lens)

        # Determine if we are using teacher forcing this iteration
        use_teacher_forcing = random.random() < teacher_forcing_ratio

        # 3. Decode one time step at a time:
        # for t in range(max_target_len):
        """
        def forward(self, tgt_pad, dec_init_state, enc_hiddens, src_lens):        
        tgt_pad:       (B, T_tgt) includes <bos> ... <eos>
        dec_init_state: (h0_dec, c0_dec) each (B, H)
        enc_hiddens:   (B, T_src, 2H)
        src_lens:      (B,)

        returns:
          attn_vecs: (B, T_tgt-1, H)
        """
        dec_init_state = decoder_init(h_n, c_n)
        attn_vecs = decoder(
            tgt_pad,
            dec_init_state,
            enc_hiddens,
            src_lens,
        )

        # - apply teacher forcing with probability `teacher_forcing_ratio`
        # - otherwise, feed the decoder’s own prediction as the next input
        if use_teacher_forcing:
            decoder_input = target_variable[t].view(1, -1)
        else:
            _, topi = decoder_output.topk(1)
            decoder_input = topi.transpose(0, 1).detach().to(device)

        # 4. Compute and accumulate masked loss.
        mask_loss, n_total = maskNLLLoss(
            inp=decoder_output,
            target=target_variable[t],
            mask=mask[t],
        )
        loss += mask_loss
        print_losses.append(mask_loss.item() * n_total)
        n_totals += n_total

        # 5. Backpropagate gradients.
        loss.backward()

        # 6. Clip gradients.
        _ = nn.utils.clip_grad_norm_(encoder.parameters(), clip)
        _ = nn.utils.clip_grad_norm_(decoder.parameters(), clip)

        # 7. Adjust model weights.
        encoder_optimizer.step()
        decoder_optimizer.step()
# Entry Point — Hit Run / Debug on this file directly!
# ---------------------------------------------------------------------------


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    train_loader, val_loader, (test_pt, test_en) = prepare_data()

    # >>> CELL: anHH0EC7xs0K (Training)
    # TODO: Implement

    epochs = 25
    hidden_size = 500
    dropout = 0.1
    batch_size = 64

    clip = 50.0
    teacher_forcing_ratio = 1.0
    learning_rate = 0.0001
    decoder_learning_ratio = 5.0
    print_every = 1

    src_vocab_size = len(pt_vocab)
    tgt_vocab_size = len(en_vocab)

    src_pad_idx = pt_vocab.stoi[PAD_TOKEN]
    tgt_pad_idx = en_vocab.stoi[PAD_TOKEN]

    print('Building encoder and decoder ...')
    # Initialize encoder & decoder models
    encoder = EncoderBiLSTM(src_vocab_size, hidden_size, hidden_size, src_pad_idx, dropout)
    decoder = Decoder(tgt_vocab_size, hidden_size, hidden_size, tgt_pad_idx, dropout)
    decoder_init = DecoderInit(hidden_size)

    print('Building optimizers ...')
    encoder_optimizer = optim.Adam(encoder.parameters(), lr=learning_rate)
    decoder_optimizer = optim.Adam(
        decoder.parameters(),
        lr=learning_rate * decoder_learning_ratio,
    )
    loss_function = nn.CrossEntropyLoss()

    """
    The model is trained for 25 epochs using the Adam optimizer. 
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
    for epoch in range(epochs):

        loss = train(
            train_loader,
            encoder,
            encoder_optimizer,
            decoder,
            decoder_init,
            decoder_optimizer,
            batch_size,
            clip,
            teacher_forcing_ratio,
        )

        # After each training epoch, the model is evaluated on a held-out validation
        # set
        #     (without updating parameters).
        for train_pt, val_pt in val_loader:
            evaluate()

        # Return average loss per non-pad token
        return sum(print_losses) / n_totals

    # <<< CELL: anHH0EC7xs0K

    # >>> CELL: Bd8Fg-MhmGAB (BLEU Evaluation)
    # TODO: Implement
    # <<< CELL: Bd8Fg-MhmGAB


def evaluate(encoder, decoder, searcher, voc, sentence):
    """
    Evaluate a single input sentence using greedy decoding.
    Out-of-vocabulary words are mapped to UNK_token.
    """

    # Ensure dropout layers are in train mode
    encoder.eval()
    decoder.eval()

    # words -> indexes (UNK-safe)
    indexes = [
                  voc.word2index.get(word, UNK_token)
                  for word in sentence.split(' ')
              ] + [EOS_token]

    indexes_batch = [indexes]

    # Create lengths tensor
    lengths = torch.tensor([len(indexes)])

    # Prepare input batch (max_length, batch_size=1)
    input_batch = torch.LongTensor(indexes_batch).transpose(0, 1)
    input_batch = input_batch.to(device)
    lengths = lengths.to("cpu")

    # Decode sentence
    tokens, scores = searcher(input_batch, lengths, max_length)

    # indexes -> words
    decoded_words = [voc.index2word[token.item()] for token in tokens]
    return decoded_words


def evaluateInput(encoder, decoder, searcher, voc):
    """
    Interactive chatbot interface.
    Type 'q' or 'quit' to exit.
    """
    while True:
        # Get input sentence
        input_sentence = input('> ')
        if input_sentence in ('q', 'quit'):
            break

        # Normalize input
        input_sentence = normalizeString(input_sentence)

        # Evaluate sentence
        output_words = evaluate(encoder, decoder, searcher, voc, input_sentence)

        # Remove EOS and PAD tokens from output
        output_words = [w for w in output_words if w not in ('EOS', 'PAD')]

        print('Bot:', ' '.join(output_words))


if __name__ == "__main__":
    main()
