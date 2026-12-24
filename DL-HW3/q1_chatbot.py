"""Question 1 — Chatbot Tutorial (Seq2Seq with Luong Attention).

Edit and debug this file directly in your IDE.
When ready, run `sync_to_notebook.py` to sync marked `# >>> CELL: ...` blocks
back into the matching cells of `DL-HW3.ipynb`.
"""

import codecs
import csv
import itertools
import json
import math
import os
import random
import re
import ssl
import unicodedata
import urllib.request
import zipfile

import certifi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

USE_CUDA = torch.cuda.is_available()
device = torch.device("cuda" if USE_CUDA else "cpu")
print('Device:', device)

# ---------------------------------------------------------------------------
# Constants & module-level state shared with notebook-style functions
# ---------------------------------------------------------------------------
PAD_token = 0  # Used for padding short sentences
SOS_token = 1  # Start-of-sentence token
EOS_token = 2  # End-of-sentence token
UNK_token = 3  # Unknown word token

MAX_LENGTH = 10  # Maximum sentence length to consider
MIN_COUNT = 3  # Minimum word count threshold for trimming

corpus = "movie-corpus"
corpus_name = "movie-corpus"
save_dir = os.path.join("data", "save")

# Populated in main() before training/evaluation
hidden_size = 500
teacher_forcing_ratio = 1.0
checkpoint = None
decoder = None


# ---------------------------------------------------------------------------
# Data Loading & Preprocessing
# ---------------------------------------------------------------------------
def download_corpus():
    os.makedirs("data", exist_ok=True)
    zip_path = os.path.join("data", "movie-corpus.zip")
    extract_dir = os.path.join("data", "movie-corpus")
    url = ("https://zissou.infosci.cornell.edu/convokit/datasets/movie-corpus/movie"
           "-corpus.zip")

    if not os.path.exists(extract_dir):
        if not os.path.exists(zip_path):
            ctx = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(url, context=ctx) as resp, open(
                    zip_path,
                    "wb",
            ) as f:
                f.write(resp.read())
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall("data")


def printLines(file, n=10):
    with open(file, "rb") as datafile:
        lines = datafile.readlines()
    for line in lines[:n]:
        print(line)


# Splits each line of the file to create lines and conversations
def loadLinesAndConversations(fileName):
    lines = {}
    conversations = {}
    with open(fileName, "r", encoding="iso-8859-1") as f:
        for line in f:
            lineJson = json.loads(line)
            # Extract fields for line object
            lineObj = {}
            lineObj["lineID"] = lineJson["id"]
            lineObj["characterID"] = lineJson["speaker"]
            lineObj["text"] = lineJson["text"]
            lines[lineObj["lineID"]] = lineObj

            # Extract fields for conversation object
            if lineJson["conversation_id"] not in conversations:
                convObj = {}
                convObj["conversationID"] = lineJson["conversation_id"]
                convObj["movieID"] = lineJson["meta"]["movie_id"]
                convObj["lines"] = [lineObj]
            else:
                convObj = conversations[lineJson["conversation_id"]]
                convObj["lines"].insert(0, lineObj)
            conversations[convObj["conversationID"]] = convObj

    return lines, conversations


# Extracts pairs of sentences from conversations
def extractSentencePairs(conversations):
    qa_pairs = []
    for conversation in conversations.values():
        # Iterate over all the lines of the conversation
        for i in range(
                len(conversation["lines"]) - 1,
        ):  # We ignore the last line (no answer for it)
            inputLine = conversation["lines"][i]["text"].strip()
            targetLine = conversation["lines"][i + 1]["text"].strip()
            # Filter wrong samples (if one of the lists is empty)
            if inputLine and targetLine:
                qa_pairs.append([inputLine, targetLine])
    return qa_pairs


class Voc:
    def __init__(self, name):
        self.name = name
        self.trimmed = False
        self.word2index = {}
        self.word2count = {}
        self.index2word = {
            PAD_token: "PAD",
            SOS_token: "SOS",
            EOS_token: "EOS",
            UNK_token: "UNK",
        }
        self.num_words = 4  # Count default tokens

    def addSentence(self, sentence):
        for word in sentence.split(" "):
            self.addWord(word)

    def addWord(self, word):
        if word not in self.word2index:
            self.word2index[word] = self.num_words
            self.word2count[word] = 1
            self.index2word[self.num_words] = word
            self.num_words += 1
        else:
            self.word2count[word] += 1

    # Remove words below a certain count threshold
    def trim(self, min_count):
        if self.trimmed:
            return
        self.trimmed = True

        keep_words = []
        for k, v in self.word2count.items():
            if v >= min_count:
                keep_words.append(k)

        print(
            "keep_words {} / {} = {:.4f}".format(
                len(keep_words),
                len(self.word2index),
                len(keep_words) / len(self.word2index),
            ),
        )

        # Reinitialize dictionaries
        self.word2index = {}
        self.word2count = {}
        self.index2word = {
            PAD_token: "PAD",
            SOS_token: "SOS",
            EOS_token: "EOS",
            UNK_token: "UNK",
        }
        self.num_words = 4  # Count default tokens

        for word in keep_words:
            self.addWord(word)


def unicodeToAscii(s):
    return "".join(
        c for c in unicodedata.normalize("NFD", s)
            if unicodedata.category(c) != "Mn"
    )


def normalizeString(s):
    s = unicodeToAscii(s.lower().strip())
    s = re.sub(r"([.!?])", r" \1", s)
    s = re.sub(r"[^a-zA-Z.!?]+", r" ", s)
    s = re.sub(r"\s+", r" ", s).strip()
    return s


def readVocs(datafile, corpus_name):
    print("Reading lines...")
    lines = open(datafile, encoding="utf-8").read().strip().split("\n")
    pairs = [[normalizeString(s) for s in l.split("\t")] for l in lines]
    voc = Voc(corpus_name)
    return voc, pairs


def filterPair(p):
    return len(p[0].split(" ")) < MAX_LENGTH and len(p[1].split(" ")) < MAX_LENGTH


def filterPairs(pairs):
    return [pair for pair in pairs if filterPair(pair)]


def loadPrepareData(corpus, corpus_name, datafile, save_dir):
    print("Start preparing training data ...")
    voc, pairs = readVocs(datafile, corpus_name)
    print("Read {!s} sentence pairs".format(len(pairs)))
    pairs = filterPairs(pairs)
    print("Trimmed to {!s} sentence pairs".format(len(pairs)))
    print("Counting words...")
    for pair in pairs:
        voc.addSentence(pair[0])
        voc.addSentence(pair[1])
    print("Counted words:", voc.num_words)
    return voc, pairs


def trimRareWords(voc, pairs, MIN_COUNT):
    # Trim words used under the MIN_COUNT from the voc
    voc.trim(MIN_COUNT)
    # Filter out pairs with trimmed words
    keep_pairs = []
    for pair in pairs:
        input_sentence = pair[0]
        output_sentence = pair[1]
        keep_input = True
        keep_output = True
        # Check input sentence
        for word in input_sentence.split(" "):
            if word not in voc.word2index:
                keep_input = False
                break
        # Check output sentence
        for word in output_sentence.split(" "):
            if word not in voc.word2index:
                keep_output = False
                break

        # Only keep pairs that do not contain trimmed word(s) in their input or
        # output sentence
        if keep_input and keep_output:
            keep_pairs.append(pair)

    print(
        "Trimmed from {} pairs to {}, {:.4f} of total".format(
            len(pairs), len(keep_pairs), len(keep_pairs) / len(pairs),
        ),
    )
    return keep_pairs


# ---------------------------------------------------------------------------
# Preparing Data for the Model
# ---------------------------------------------------------------------------
def indexesFromSentence(voc, sentence):
    return [voc.word2index.get(word, UNK_token) for word in sentence.split(" ")] + [
        EOS_token,
    ]


def zeroPadding(l, fillvalue=PAD_token):
    return list(itertools.zip_longest(*l, fillvalue=fillvalue))


def binaryMatrix(l, value=PAD_token):
    m = []
    for i, seq in enumerate(l):
        m.append([])
        for token in seq:
            if token == PAD_token:
                m[i].append(0)
            else:
                m[i].append(1)
    return m


# Returns padded input sequence tensor and lengths
def inputVar(l, voc):
    indexes_batch = [indexesFromSentence(voc, sentence) for sentence in l]
    lengths = torch.tensor([len(indexes) for indexes in indexes_batch])
    padList = zeroPadding(indexes_batch)
    padVar = torch.LongTensor(padList)
    return padVar, lengths


# Returns padded target sequence tensor, padding mask, and max target length
def outputVar(l, voc):
    indexes_batch = [indexesFromSentence(voc, sentence) for sentence in l]
    max_target_len = max(len(indexes) for indexes in indexes_batch)
    padList = zeroPadding(indexes_batch)
    mask = binaryMatrix(padList)
    mask = torch.BoolTensor(mask)
    padVar = torch.LongTensor(padList)
    return padVar, mask, max_target_len


# Returns all items for a given batch of sentence pairs
def batch2TrainData(voc, pair_batch):
    # Sort pairs by input sentence length (descending)
    pair_batch.sort(key=lambda x: len(x[0].split(" ")), reverse=True)

    input_batch, output_batch = [], []
    for pair in pair_batch:
        input_batch.append(pair[0])
        output_batch.append(pair[1])

    inp, lengths = inputVar(input_batch, voc)
    output, mask, max_target_len = outputVar(output_batch, voc)
    return inp, lengths, output, mask, max_target_len


# ---------------------------------------------------------------------------
# Model Architecture (synced to DL-HW3.ipynb)
# ---------------------------------------------------------------------------
# >>> CELL: EtkW86wKlI9V (EncoderRNN)
class EncoderRNN(nn.Module):
    def __init__(self, hidden_size, embedding, n_layers=1, dropout=0):
        # TODO: Implement
        super().__init__()

        dropout = (0 if n_layers == 1 else dropout)

        self.hidden_size = hidden_size
        self.n_layers = n_layers

        self._embedding = embedding
        self._gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            dropout=dropout,
            num_layers=n_layers,
            bidirectional=True,
        )

    def forward(self, input_seq, input_lengths, hidden=None):
        # TODO: Implement

        embedded_input_seq = self._embedding(input_seq)
        packed_sequence = pack_padded_sequence(embedded_input_seq, input_lengths.cpu())

        y, h = self._gru(packed_sequence, hidden)
        # return back to a single tensor format
        outputs, _ = pad_packed_sequence(y)

        # sum of bidirectional outputs
        outputs = outputs[:, :, :self.hidden_size] + outputs[:, :, self.hidden_size:]
        return outputs, h


# <<< CELL: EtkW86wKlI9V


# >>> CELL: KHmecq2klos8 (Attn)
class Attn(nn.Module):
    def __init__(self, method, hidden_size):
        super().__init__()

        # validate method
        if method not in ("dot", "general", "concat"):
            raise ValueError("Invalid attention method: " + method)

        # define parameters for the chosen attention method
        self._method = method

        if "general" == method:
            self.attn = nn.Linear(hidden_size, hidden_size)

        if "concat" == method:
            self.attn = nn.Linear(hidden_size * 2, hidden_size)
            self.v = nn.Parameter(torch.randn(hidden_size))

    def forward(self, hidden, encoder_outputs):
        """At a given decoding step, the attention mechanism computes an alignment
        score between the current decoder
        hidden state and each encoder output."""
        score_fn = getattr(self, self._method)

        # compute attention energies
        attn_energies = score_fn(hidden, encoder_outputs)  # (B, 1, S)

        # normalize with softmax
        # return attention weights of shape (batch_size, 1, max_length)
        return F.softmax(attn_energies, dim=-1)  # (B, 1, S)

    def dot(self, h_t, h_s_t):
        # (B, 1, H) @ (B, H, S) -> (B, 1, S)
        return torch.bmm(h_t.transpose(0, 1), h_s_t.permute(1, 2, 0))

    def general(self, h_t, h_s_t):
        energy = self.attn(h_s_t)  # (S, B, H)
        return torch.bmm(h_t.transpose(0, 1), energy.permute(1, 2, 0))

    def concat(self, h_t, h_s_t):
        S, B, _ = h_s_t.shape
        cat = torch.cat((h_t.expand(S, -1, -1), h_s_t), dim=2)  # (S, B, 2H)
        energy = torch.tanh(self.attn(cat))  # (S, B, H)
        v = self.v.view(1, 1, -1).expand(B, -1, -1)  # (B, 1, H)
        # (B, 1, H) @ (B, H, S) -> (B, 1, S)
        return torch.bmm(v, energy.permute(1, 2, 0))


# <<< CELL: KHmecq2klos8


# >>> CELL: VnQq5GgYoMvF (LuongAttnDecoderRNN)
class LuongAttnDecoderRNN(nn.Module):

    def __init__(
        self,
        attn_model,
        embedding,
        hidden_size,
        output_size,
        n_layers=1,
        dropout=0.1,
    ):
        super().__init__()

        self._att_model = Attn(attn_model, hidden_size)
        self._embedding = embedding
        self.n_layers = n_layers

        dropout = (0 if n_layers == 1 else dropout)

        self._gru = nn.GRU(
            input_size=hidden_size,
            hidden_size=hidden_size,
            dropout=dropout,
            num_layers=n_layers,
        )

        self._fc = nn.Linear(hidden_size, output_size)
        self.concat = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, input_step, last_hidden, encoder_outputs):
        # At each decoding step, the decoder should:

        # 1. Embed the current input token.
        embedded = self._embedding(input_step)

        # 2. Run one GRU step to update the decoder hidden state.
        y, h = self._gru(embedded, last_hidden)

        # 3. Compute attention weights using the current decoder state and encoder
        # outputs.
        weights = self._att_model(y, encoder_outputs)

        # 4. Use the attention weights to compute a context vector.
        # weighted sum of encoder outputs
        # (B, 1, S) @ (B, S, H) -> (B, 1, H)
        context = weights.bmm(encoder_outputs.transpose(0, 1))

        # 5. Combine the decoder state and context vector.
        gru_output = y.squeeze(0)  # (B, H)
        context = context.squeeze(1)  # (B, H)
        concat_input = torch.cat((gru_output, context), dim=1)  # (B, 2H)
        concat_output = torch.tanh(self.concat(concat_input))  # (B, H)

        # 6. Predict a probability distribution over the vocabulary.
        # Predict next word probabilities: (B, output_size)
        output = F.softmax(self._fc(concat_output), dim=1)
        return output, h


# <<< CELL: VnQq5GgYoMvF


# ---------------------------------------------------------------------------
# Training Procedure (synced to DL-HW3.ipynb)
# ---------------------------------------------------------------------------
# >>> CELL: Wmsmc_8D3Ufi (maskNLLLoss)
def maskNLLLoss(inp, target, mask):
    """
    inp:    (batch_size, vocab_size) softmax probabilities
    target: (batch_size,) target token indices
    mask:   (batch_size,) boolean mask (True for valid tokens, False for PAD)
    """
    nTotal = mask.sum()
    crossEntropy = -torch.log(torch.gather(inp, 1, target.view(-1, 1)).squeeze(1))
    loss = crossEntropy.masked_select(mask).mean()
    loss = loss.to(device)
    return loss, nTotal.item()


# <<< CELL: Wmsmc_8D3Ufi


# >>> CELL: slCS1Ee3_cBW (train)
def train(
    input_variable, lengths, target_variable, mask, max_target_len,
    encoder, decoder, embedding,
    encoder_optimizer, decoder_optimizer,
    batch_size, clip, max_length=MAX_LENGTH,
):
    """
    Performs a single mini-batch update step.

    Inputs:
        input_variable:  (max_input_len, batch_size)
        lengths:         (batch_size,)  (must be on CPU for packing)
        target_variable: (max_target_len, batch_size)
        mask:            (max_target_len, batch_size) boolean
        max_target_len:  int

    Returns:
        avg_loss: average masked loss per non-PAD token (float)
    """

    # Zero gradients
    encoder_optimizer.zero_grad()
    decoder_optimizer.zero_grad()

    # Move tensors to the correct device
    input_variable = input_variable.to(device)
    target_variable = target_variable.to(device)
    mask = mask.to(device)
    lengths = lengths.to("cpu")  # required by pack_padded_sequence

    # Initialize variables
    loss = 0
    print_losses = []
    n_totals = 0

    # **Sequence of Operations**

    # 1. Forward pass the input batch through the encoder.
    encoder_output, encoder_hidden = encoder(input_variable, lengths)

    # 2. Initialize the decoder input with `SOS_token`
    # and the decoder hidden state with the encoder’s final hidden state.
    decoder_input = torch.LongTensor([[SOS_token for _ in range(batch_size)]]).to(
        device,
    )
    decoder_hidden = encoder_hidden[
        :decoder.n_layers
    ]  # bidirectional vs unidirectional

    # Determine if we are using teacher forcing this iteration
    use_teacher_forcing = random.random() < teacher_forcing_ratio

    # 3. Decode one time step at a time:
    for t in range(max_target_len):
        decoder_output, decoder_hidden = decoder(
            decoder_input,
            decoder_hidden,
            encoder_output,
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

    # Return average loss per non-pad token
    return sum(print_losses) / n_totals


# <<< CELL: slCS1Ee3_cBW


# >>> CELL: pu0PNcyoGEvo (trainIters)
def trainIters(
    model_name, voc, pairs, encoder, decoder, encoder_optimizer, decoder_optimizer,
    embedding, encoder_n_layers, decoder_n_layers, save_dir, n_iteration,
    batch_size, print_every, save_every, clip, corpus_name, loadFilename,
):
    training_batches = [
        batch2TrainData(voc, [random.choice(pairs) for _ in range(batch_size)])
        for _ in range(n_iteration)
    ]

    print('Initializing ...')
    start_iteration = 1
    print_loss = 0

    if loadFilename:
        start_iteration = checkpoint['iteration'] + 1

    print("Training...")
    for iteration in range(start_iteration, n_iteration + 1):
        input_variable, lengths, target_variable, mask, max_target_len = (
            training_batches)[
            iteration - 1
        ]

        loss = train(
            input_variable, lengths, target_variable, mask, max_target_len,
            encoder, decoder, embedding,
            encoder_optimizer, decoder_optimizer,
            batch_size, clip,
        )

        print_loss += loss

        if iteration % print_every == 0:
            print_loss_avg = print_loss / print_every
            print(
                f"Iteration: {iteration} / {n_iteration}; Percent complete: "
                f"{iteration / n_iteration * 100:.1f}%; Average loss: "
                f"{print_loss_avg:.4f}",
            )
            print_loss = 0

        if iteration % save_every == 0:
            directory = os.path.join(
                save_dir, model_name, corpus_name,
                f'{encoder_n_layers}-{decoder_n_layers}_{hidden_size}',
            )
            os.makedirs(directory, exist_ok=True)

            torch.save(
                {
                    'iteration': iteration,
                    'en': encoder.state_dict(),
                    'de': decoder.state_dict(),
                    'en_opt': encoder_optimizer.state_dict(),
                    'de_opt': decoder_optimizer.state_dict(),
                    'loss': loss,
                    'voc_dict': voc.__dict__,
                    'embedding': embedding.state_dict(),
                }, os.path.join(directory, f'{iteration}_checkpoint.tar'),
            )


# <<< CELL: pu0PNcyoGEvo


# ---------------------------------------------------------------------------
# Decoding & Evaluation (synced to DL-HW3.ipynb)
# ---------------------------------------------------------------------------
# >>> CELL: 90nlU-80OB_Q (GreedySearchDecoder)
class GreedySearchDecoder(nn.Module):
    def __init__(self, encoder, decoder):
        super(GreedySearchDecoder, self).__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, input_seq, input_length, max_length):
        # Forward input through encoder model
        encoder_outputs, encoder_hidden = self.encoder(input_seq, input_length)
        # Prepare encoder's final hidden layer to be first hidden input to the decoder
        decoder_hidden = encoder_hidden[:decoder.n_layers]
        # Initialize decoder input with SOS_token
        decoder_input = torch.ones(1, 1, device=device, dtype=torch.long) * SOS_token
        # Initialize tensors to append decoded words to
        all_tokens = torch.zeros([0], device=device, dtype=torch.long)
        all_scores = torch.zeros([0], device=device)
        # Iteratively decode one word token at a time
        for _ in range(max_length):
            # Forward pass through decoder
            decoder_output, decoder_hidden = self.decoder(
                decoder_input,
                decoder_hidden,
                encoder_outputs,
            )
            # Obtain most likely word token and its softmax score
            decoder_scores, decoder_input = torch.max(decoder_output, dim=1)
            # Record token and score
            all_tokens = torch.cat((all_tokens, decoder_input), dim=0)
            all_scores = torch.cat((all_scores, decoder_scores), dim=0)
            # Prepare current token to be next decoder input (add a dimension)
            decoder_input = torch.unsqueeze(decoder_input, 0)
        # Return collections of word tokens and scores
        return all_tokens, all_scores


# <<< CELL: 90nlU-80OB_Q


# >>> CELL: XlnrdhjeOnBV (evaluate & evaluateInput)
def evaluate(encoder, decoder, searcher, voc, sentence, max_length=MAX_LENGTH):
    """
    Evaluate a single input sentence using greedy decoding.
    Out-of-vocabulary words are mapped to UNK_token.
    """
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


# <<< CELL: XlnrdhjeOnBV


# >>> CELL: BmxxhuysvMiY (BeamSearchDecoder)
class BeamSearchDecoder(nn.Module):
    def __init__(self, encoder, decoder, beam_size=5):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.beam_size = beam_size

    def forward(self, input_seq, input_length, max_length):
        encoder_outputs, encoder_hidden = self.encoder(input_seq, input_length)
        decoder_hidden = encoder_hidden[:self.decoder.n_layers]

        # Each beam: (tokens, step_log_probs, hidden)
        beams = [([SOS_token], [], decoder_hidden)]
        completed = []

        for _ in range(max_length):
            candidates = []
            for tokens, scores, hidden in beams:
                decoder_input = torch.tensor([[tokens[-1]]], device=device, dtype=torch.long)
                output, next_hidden = self.decoder(decoder_input, hidden, encoder_outputs)
                log_probs = torch.log(output.squeeze(0).clamp(min=1e-12))
                top_lp, top_idx = torch.topk(log_probs, self.beam_size)

                for lp, idx in zip(top_lp.tolist(), top_idx.tolist()):
                    candidates.append((tokens + [idx], scores + [lp], next_hidden))

            if not candidates:
                break

            candidates.sort(key=lambda b: sum(b[1]), reverse=True)
            beams = []
            for cand in candidates[:self.beam_size]:
                (completed if cand[0][-1] == EOS_token else beams).append(cand)

        best_tokens, best_scores, _ = max(completed or beams, key=lambda b: sum(b[1]))
        return (
            torch.tensor(best_tokens[1:], device=device, dtype=torch.long),
            torch.tensor(best_scores, device=device),
        )
# <<< CELL: BmxxhuysvMiY


# ---------------------------------------------------------------------------
# Entry Point — Hit Run / Debug on this file directly!
# ---------------------------------------------------------------------------
def prepare_data(rebuild_formatted=False):
    datafile = os.path.join(corpus, "formatted_movie_lines.txt")
    if rebuild_formatted or not os.path.exists(datafile):
        delimiter = str(codecs.decode("\t", "unicode_escape"))
        print("\nProcessing corpus into lines and conversations...")
        _, conversations = loadLinesAndConversations(
            os.path.join(corpus, "utterances.jsonl"),
        )
        print("\nWriting newly formatted file...")
        with open(datafile, "w", encoding="utf-8") as outputfile:
            writer = csv.writer(outputfile, delimiter=delimiter, lineterminator="\n")
            for pair in extractSentencePairs(conversations):
                writer.writerow(pair)

    voc, pairs = loadPrepareData(corpus, corpus_name, datafile, save_dir)
    pairs = trimRareWords(voc, pairs, MIN_COUNT)
    return voc, pairs


def main(run_training=True, run_chat=False, run_beam_chat=False):
    # Ensure relative paths ("movie-corpus", "data/save") work from any working
    # directory
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    voc, pairs = prepare_data()

    global hidden_size, checkpoint, decoder, teacher_forcing_ratio

    # >>> CELL: rVFEfeXfXo2l (Configure & build models)
    # Configure models
    model_name = 'cb_model'
    attn_model = 'dot'
    # attn_model = 'general'
    # attn_model = 'concat'
    hidden_size = 500
    encoder_n_layers = 2
    decoder_n_layers = 2
    dropout = 0.1
    batch_size = 64

    # Set checkpoint to load from; set to None if starting from scratch
    loadFilename = None
    checkpoint_iter = 4000
    loadFilename = os.path.join(save_dir, model_name, corpus_name,
                               '{}-{}_{}'.format(encoder_n_layers,
                               decoder_n_layers, hidden_size),
                               '{}_checkpoint.tar'.format(checkpoint_iter))

    # Load model if a loadFilename is provided and exists
    if loadFilename and not os.path.exists(loadFilename):
        print(f"Checkpoint not found at {loadFilename}; starting from scratch.")
        loadFilename = None

    if loadFilename:
        checkpoint = torch.load(loadFilename, map_location=device)
        encoder_sd = checkpoint['en']
        decoder_sd = checkpoint['de']
        encoder_optimizer_sd = checkpoint['en_opt']
        decoder_optimizer_sd = checkpoint['de_opt']
        embedding_sd = checkpoint['embedding']
        voc.__dict__ = checkpoint['voc_dict']

    print('Building encoder and decoder ...')
    # Initialize word embeddings
    embedding = nn.Embedding(voc.num_words, hidden_size)
    if loadFilename:
        embedding.load_state_dict(embedding_sd)
    # Initialize encoder & decoder models
    encoder = EncoderRNN(hidden_size, embedding, encoder_n_layers, dropout)
    decoder = LuongAttnDecoderRNN(
        attn_model,
        embedding,
        hidden_size,
        voc.num_words,
        decoder_n_layers,
        dropout,
    )


    if loadFilename:
        encoder.load_state_dict(encoder_sd)
        decoder.load_state_dict(decoder_sd)
    # Use appropriate device
    encoder = encoder.to(device)
    decoder = decoder.to(device)
    print('Models built and ready to go!')
    # <<< CELL: rVFEfeXfXo2l

    if run_training:
        # >>> CELL: UllNVty_XyH7 (Run Training)
        # Configure training/optimization
        clip = 50.0
        teacher_forcing_ratio = 1.0
        learning_rate = 0.0001
        decoder_learning_ratio = 5.0
        n_iteration = 4000
        print_every = 100
        save_every = 500

        # Ensure dropout layers are in train mode
        encoder.train()
        decoder.train()

        # Initialize optimizers
        print('Building optimizers ...')
        encoder_optimizer = optim.Adam(encoder.parameters(), lr=learning_rate)
        decoder_optimizer = optim.Adam(
            decoder.parameters(),
            lr=learning_rate * decoder_learning_ratio,
        )
        if loadFilename:
            encoder_optimizer.load_state_dict(encoder_optimizer_sd)
            decoder_optimizer.load_state_dict(decoder_optimizer_sd)

        # Move optimizer state tensors to the active device
        for state in encoder_optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

        for state in decoder_optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

        # Run training iterations
        print("Starting Training!")
        trainIters(
            model_name,
            voc,
            pairs,
            encoder,
            decoder,
            encoder_optimizer,
            decoder_optimizer,
            embedding,
            encoder_n_layers,
            decoder_n_layers,
            save_dir,
            n_iteration,
            batch_size,
            print_every,
            save_every,
            clip,
            corpus_name,
            loadFilename,
        )
        # <<< CELL: UllNVty_XyH7

    if run_chat:
        encoder.eval()
        decoder.eval()
        searcher = GreedySearchDecoder(encoder, decoder)
        evaluateInput(encoder, decoder, searcher, voc)

    if run_beam_chat:
        encoder.eval()
        decoder.eval()
        greedy_searcher = GreedySearchDecoder(encoder, decoder)
        beam_searcher = BeamSearchDecoder(encoder, decoder)
        evaluateInput(encoder, decoder, greedy_searcher, voc)
        evaluateInput(encoder, decoder, beam_searcher, voc)

if __name__ == "__main__":
    main(run_training=False, run_chat=False, run_beam_chat=True)
