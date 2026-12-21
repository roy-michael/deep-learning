# Deep Learning: Assignment #3
## Submission date: 27/12/2026, 23:59.
### Topics:
- RNNs
- GRUs
- LSTMs
- Attention Mechanisms

**Submitted by:**

- **Student 1 — Name, ID**
- **Student 2 — Name, ID**

### Assignment Instructions

- Submissions must be completed **in pairs only**. Include both students' full names and ID numbers at the top of the notebook.

- Keep your code **clean, concise, and readable**.

- You may work in your preferred IDE, but you **must** paste your final code into the **corresponding notebook cells** and run it there.

- **Write all textual answers in red** (e.g., using `<span style="color:red">your answer here</span>`).

- All figures, printed results, and other outputs must remain visible in the notebook. **Run all cells** before submitting, and **do not clear the outputs**.

- Use **relative paths only** for code you write. The denoising datasets should be placed under `./data`. The pre-provided CamVid setup cells in Question 2 are retained from last year.

**Important:** The use of ChatGPT and other AI tools is permitted. However, your solutions must rely **only on methods and concepts covered in the course**, and you must **fully understand and be able to explain every part of your submission**. You are responsible for the correctness and originality of your work. Plagiarism or violations of this policy may result in **a grade of zero and disciplinary action**.

## Question 1 — Chatbot Tutorial (35 Points)

In this tutorial, we explore a classical and instructive application of
**recurrent sequence-to-sequence (seq2seq) models**: building a neural
chatbot. Chatbots provide a natural and intuitive testbed for studying
sequence models, as they require processing variable-length input
sequences and generating coherent variable-length outputs, one token at
a time.

Conversational agents are a long-standing and active research topic in
artificial intelligence. Chatbots appear in a wide range of practical
settings, including customer service systems, online helpdesks, and
virtual assistants. Many deployed systems rely on **retrieval-based
models**, which select responses from a predefined set based on the input
query. While such approaches can be effective in narrowly defined
domains, they lack the flexibility required for open-domain
conversation.

Teaching a machine to generate meaningful, context-aware responses
across multiple domains remains a challenging and largely unsolved
problem. The rise of deep learning has enabled a class of **generative
conversational models**, most notably the *Neural Conversational Model*
introduced by Vinyals and Le (2015), which demonstrated that an
encoder–decoder architecture can be trained end-to-end to map input
sentences directly to output sentences.

Inspired by this line of work, we study a simplified generative chatbot
implemented using modern deep learning tools.

In this question, we will work with conversational data extracted from
movie scripts in the
[Cornell Movie-Dialogs Corpus](https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html).
Each training example consists of an input sentence and a corresponding
response sentence, forming a paired sequence-to-sequence learning task.

### Load & Preprocess Data

To start, we load the data. Download the data ZIP file
[here](https://zissou.infosci.cornell.edu/convokit/datasets/movie-corpus/movie-corpus.zip) and unzip it in the current directory, or alternalively run the following cell:

After loading the data, let’s import some necessities.

The next step is to reformat our data file and load the data into
structures that we can work with.

The [Cornell Movie-Dialogs
Corpus](https://www.cs.cornell.edu/~cristian/Cornell_Movie-Dialogs_Corpus.html)_
is a rich dataset of movie character dialog:

-  220,579 conversational exchanges between 10,292 pairs of movie
   characters
-  9,035 characters from 617 movies
-  304,713 total utterances

This dataset is large and diverse, and there is a great variation of
language formality, time periods, sentiment, etc. Our hope is that this
diversity makes our model robust to many forms of inputs and queries.

First, we’ll take a look at some lines of our datafile to see the
original format.

#### Create formatted data file

For convenience, we'll create a nicely formatted data file in which each line contains a tab-separated *query sentence* and a *response sentence* pair.

The following functions facilitate the parsing of the raw
*utterances.jsonl* data file.


In the next cell, you'll find the functions:
-  ``loadLinesAndConversations`` splits each line of the file into a dictionary of lines with fields: lineID, characterID, and text and then groups them into conversations with fields: conversationID, movieID, and lines.

-  ``extractSentencePairs`` extracts pairs of sentences from
   conversations.


> Run the code in the next cell.

Now we’ll call these functions and create the file. We’ll call it
*formatted_movie_lines.txt*.

#### Trim Data

We now move from raw text to a representation that a neural network can process.
Our next task is to build a **vocabulary** and load the **query/response pairs**
into memory.

Unlike images, text does not come with an inherent mapping to a numerical space.
A sequence model expects **integer token indices**, so we must define a mapping
from each unique word in the dataset to a discrete index.

To do this, we define a `Voc` (vocabulary) class that maintains:

- `word2index`: a mapping from each word to an integer index  
- `index2word`: the inverse mapping from indices back to words  
- `word2count`: a frequency table used for trimming rare words  
- `num_words`: the current vocabulary size  

In addition, we reserve a small set of **special tokens**:

- `PAD` for padding shorter sequences in a batch  
- `SOS` to mark the start of a sequence for the decoder  
- `EOS` to mark the end of a sequence  
- `UNK` to represent words that are not in the vocabulary  

Later, we will remove infrequent words from the vocabulary using a minimum
frequency threshold (`MIN_COUNT`). This reduces noise and decreases the effective
problem size, which often improves training stability and convergence.

We begin by converting Unicode strings to ASCII using `unicodeToAscii`.
Next, all text is lowercased and non-letter characters are removed while
preserving basic punctuation (`normalizeString`).
Finally, to promote stable training and reduce unnecessary computation,
we filter out sentence pairs whose length exceeds the `MAX_LENGTH`
threshold (`filterPairs`).

Another technique that often improves training efficiency is **trimming
rarely used words** from the vocabulary. Intuitively, words that appear
only a handful of times contribute little to the learning signal, while
significantly increasing the size of the vocabulary.

We perform trimming as a two-step process:

1. Remove words that appear fewer than `MIN_COUNT` times from the
   vocabulary.
2. Remove sentence pairs that contain any of the trimmed words, ensuring
   that all remaining training examples are fully represented in the
   vocabulary.

This procedure reduces noise, lowers the dimensionality of the problem,
and often leads to faster and more stable convergence during training.

### Preparing Data for the Model

So far, we have transformed raw conversational text into a cleaned and
trimmed set of *(input, response)* sentence pairs, along with a vocabulary
that maps words to integer indices.

However, neural sequence models do not operate directly on text. Instead,
they expect **numerical tensors** as input. In this section, we convert
our sentence pairs into padded tensors that can be efficiently processed
by the encoder–decoder model.

To accelerate training and make effective use of GPU parallelism, we will
train the model using **mini-batches** rather than individual sentence
pairs. This introduces an additional challenge: sentences within a batch
may have different lengths.

To handle variable-length sequences, we adopt the following conventions:

- Sentences are converted to sequences of word indices and terminated
  with an `EOS_token`.
- All sequences in a batch are padded to the length of the longest
  sequence using the `PAD_token`.
- Batched input tensors are shaped as  
  **(max_sequence_length, batch_size)**,  
  so that each time step can be processed across all sequences in parallel.

This layout is particularly convenient for recurrent models, which
process input one time step at a time.

In addition to the padded input and target tensors, we also construct:

- A **lengths tensor**, which stores the true (unpadded) length of each
  input sequence. This will later be used to efficiently process variable-
  length sequences.
- A **binary mask tensor** for the target sequences, where padded positions
  are marked with 0 and valid tokens with 1. This allows us to ignore padded
  values when computing the training loss.

The following helper functions implement this batching pipeline.

### Model Architecture

#### Sequence-to-Sequence Architecture

The core of our chatbot is a **sequence-to-sequence (seq2seq)** model.
The objective of a seq2seq model is to map a variable-length input
sequence to a variable-length output sequence using a fixed-size neural
network.

[Sutskever et al. (2014)](https://arxiv.org/abs/1409.3215) demonstrated
that this task can be accomplished by composing two recurrent neural
networks:

- An **encoder**, which processes the input sequence and compresses it
  into an internal representation.
- A **decoder**, which generates the output sequence one token at a time,
  conditioned on the encoder’s representation.

In the context of conversational modeling, the encoder reads the input
sentence (the query), and the decoder generates the response.

This encoder–decoder formulation underlies many modern sequence modeling
approaches in machine translation, dialogue systems, and text
generation.

#### Encoder

In this part, you will implement the **encoder** component of the
sequence-to-sequence model.

The encoder processes the input sentence one token (word) at a time.
At each time step, it produces an output vector and updates an internal
**hidden state** that summarizes the sequence observed so far.

You should implement the encoder using a **multi-layer Gated Recurrent
Unit (GRU)**, introduced by [Cho et al. (2014)](https://arxiv.org/pdf/1406.1078v3.pdf).
GRUs extend standard recurrent neural networks by incorporating gating
mechanisms that regulate information flow, enabling more effective
modeling of long-term dependencies.

Your encoder should be **bidirectional**, meaning that the input sequence is processed both forward and backward in time. The outputs of the forward and backward GRUs should be **summed** at each time step to form the final encoder output representation.

Before being passed to the GRU, word indices are mapped into a continuous vector space using an **embedding layer**, which is provided to the encoder. The embedding dimension is equal to the GRU hidden size.

When processing padded mini-batches, you must correctly pack and unpack
sequences using:

- `nn.utils.rnn.pack_padded_sequence`
- `nn.utils.rnn.pad_packed_sequence`

This ensures that the GRU does not perform unnecessary computation over
padding tokens.

**Encoder Inputs**

- `input_seq`: Padded batch of input sentences  
  Shape: *(max_length, batch_size)*

- `input_lengths`: True lengths of each sentence in the batch  
  Shape: *(batch_size)*

**Encoder Outputs**

- `outputs`: Output features from the last hidden layer of the GRU  
  (sum of bidirectional outputs)  
  Shape: *(max_length, batch_size, hidden_size)*

- `hidden`: Final hidden state of the GRU  
  Shape: *(n_layers × num_directions, batch_size, hidden_size)*

> **Code cell 32** — `EncoderRNN` in `q1_chatbot.py` (`EtkW86wKlI9V`)

#### Decoder with Attention

The decoder generates the response sequence in a token-by-token manner.
At each time step, it predicts the next word based on:

- its current hidden state,
- the previously generated word, and
- a **context vector** computed from the encoder outputs.

A limitation of vanilla seq2seq models is their reliance on a single
fixed-length context vector to represent the entire input sequence.
This bottleneck becomes particularly problematic for long input
sentences.

To address this issue, [Bahdanau et al. (2015)](https://arxiv.org/abs/1409.0473) introduced the **attention mechanism**, which allows the decoder to focus on different parts of the input sequence at each decoding step.

[Luong et al. (2015)](https://arxiv.org/abs/1508.04025) later proposed
**Global Attention**, in which the decoder attends to *all* encoder
hidden states at every time step. Attention weights are computed using
the decoder’s current hidden state and the encoder outputs via a
parameterized **score function**.

In this assignment, you will implement Luong-style global attention., which computes a soft alignment between the decoder state and the encoder outputs, producing a context vector that guides each decoding step.

At a given decoding step $t$, the attention mechanism computes an
alignment score between the current decoder hidden state $h_t$ and each encoder output $\bar{h_s}$.

Luong attention defines three possible **score functions**:

- **Dot**:  
  $\text{score}(h_t, \bar{h}_s) = h_t^\top \bar{h}_s$

- **General**:  
  $\text{score}(h_t, \bar{h}_s) = h_t^\top W \bar{h}_s$

- **Concat**:  
  $\text{score}(h_t, \bar{h}_s) = v^\top \tanh(W [h_t ; \bar{h}_s])$

The attention weights are obtained by applying a softmax over all encoder time steps. These weights are then used to compute a **context vector** as a weighted sum of encoder outputs.

> **Code cell 35** — `Attn` in `q1_chatbot.py` (`KHmecq2klos8`)

#### Decoder with Luong Attention

We now define the decoder. Unlike the encoder (which processes the entire input
sequence in one forward pass), the decoder is executed **one time step at a time**:
at each step it receives a single token and produces a probability distribution
over the vocabulary for the next token.

Concretely, at decoding step $t$:

- The input to the decoder is a tensor `input_step` of shape **(1, batch_size)**,
  containing one token per sequence.
- After embedding, this becomes **(1, batch_size, hidden_size)**.
- The decoder updates its hidden state using a unidirectional GRU.

A standard seq2seq decoder compresses the entire input into a fixed vector, which can lead to information loss—especially for longer sequences. To address this, we incorporate an **attention mechanism**.


We use **Luong et al. (2015)** global attention:
[Luong et al., 2015](https://arxiv.org/abs/1508.04025).
At each decoding step, the decoder computes attention weights over all encoder time steps, then uses these weights to form a context vector (a weighted sum of encoder outputs). This context vector summarizes the parts of the input sentence that are most relevant for predicting the next word.

At each decoding step, the decoder should:

1. Embed the current input token.
2. Run one GRU step to update the decoder hidden state.
3. Compute attention weights using the current decoder state and encoder outputs.
4. Use the attention weights to compute a context vector.
5. Combine the decoder state and context vector.
6. Predict a probability distribution over the vocabulary.

You are asked to implement both the **initialization** and **forward pass** of the Luong attention decoder according to this description.

---

**Inputs**

- `input_step`: one time step (one token) for each sequence in the batch  
  Shape: **(1, batch_size)**

- `last_hidden`: previous decoder hidden state  
  Shape: **(n_layers, batch_size, hidden_size)**

- `encoder_outputs`: encoder outputs for all time steps  
  Shape: **(max_length, batch_size, hidden_size)**

**Outputs**

- `output`: probability distribution over the vocabulary for the next token  
  Shape: **(batch_size, voc.num_words)**

- `hidden`: updated decoder hidden state  
  Shape: **(n_layers, batch_size, hidden_size)**

> **Code cell 38** — `LuongAttnDecoderRNN` in `q1_chatbot.py` (`VnQq5GgYoMvF`)

### Define Training Procedure

We now define the components required to train our seq2seq chatbot.
Training is performed over mini-batches of padded sequences, which
requires special care when computing the loss and updating model
parameters.

#### Masked Loss

Because batches contain padded sequences, not all positions in the target
tensor correspond to valid words. We therefore compute the loss only over
non-padding positions.

The function below computes a **masked negative log-likelihood loss**,
given the decoder’s output distribution, the target tokens, and a binary
mask that indicates which positions are valid (i.e., not `PAD_token`).

> **Code cell 42** — `maskNLLLoss` in `q1_chatbot.py` (`Wmsmc_8D3Ufi`)

#### Single Training Iteration

We now describe a **single training iteration**, corresponding to one
mini-batch update.

During each iteration, we apply two commonly used techniques to improve
training stability and convergence:

- **Teacher forcing**: with some probability, the decoder receives the
  ground-truth token as its next input instead of its own prediction.
  This can significantly speed up training, but excessive teacher
  forcing may lead to poor performance at inference time.

- **Gradient clipping**: gradients are clipped to a maximum norm to
  prevent the exploding gradient problem, which is particularly common
  in recurrent neural networks.

The sequence of operations for a single iteration is as follows:

#### Single Training Iteration (Implement)

In this part you will implement a **single mini-batch update** for the
seq2seq chatbot.

You must handle two key ideas we covered in class:

- **Teacher forcing**: with some probability, `teacher_forcing_ratio`, feed the ground-truth token as the next decoder input; otherwise, feed the model’s own prediction.
- **Gradient clipping**: clip gradient norms to avoid exploding gradients in RNN training.

Your implementation should follow this high-level sequence:

**Sequence of Operations**

1. Forward pass the input batch through the encoder.
2. Initialize the decoder input with `SOS_token` and the decoder hidden
   state with the encoder’s final hidden state.
3. Decode one time step at a time:
   - apply teacher forcing with probability `teacher_forcing_ratio`
   - otherwise, feed the decoder’s own prediction as the next input
4. Compute and accumulate masked loss.
5. Backpropagate gradients.
6. Clip gradients.

Complete the function `train(...)` so that it performs one full mini-batch training update according to the sequence of operations described abov

> **Code cell 47** — `train` in `q1_chatbot.py` (`slCS1Ee3_cBW`)

#### Training Loop

We now wrap the single training iteration into a full training loop.
At each iteration, a random mini-batch is sampled and one parameter
update is performed.

We periodically print training statistics and save model checkpoints,
which include the encoder and decoder parameters, optimizer states, and
vocabulary information.

> **Code cell 49** — `trainIters` in `q1_chatbot.py` (`pu0PNcyoGEvo`)

### Model Evaluation

After training the chatbot model, we would like to interact with it and
generate responses to user-provided input sentences. To do so, we must
define how the decoder generates an output sequence from the encoded
input.

During training, the decoder may receive ground-truth tokens as input
(teacher forcing). During evaluation, however, the model must rely
entirely on its own predictions. This requires defining an explicit
**decoding strategy**.

#### Greedy Decoding

We use **greedy decoding** to generate responses at evaluation time.
At each decoding step, greedy decoding selects the word with the highest predicted probability from the decoder’s output distribution.

Formally, given the decoder output distribution at time step $t$,
greedy decoding chooses:

$$
\hat{w}_t = \arg\max_w \; p(w \mid w_{<t}, x)
$$

Greedy decoding is optimal at the level of individual time steps, though it does not guarantee a globally optimal sequence. Despite this
limitation, it is simple, efficient, and serves as a strong baseline for sequence generation.

To implement greedy decoding, we define a `GreedySearchDecoder` module.
This module wraps the encoder and decoder and performs decoding one time step at a time.

Given an input sentence, decoding proceeds as follows:

**Computation Graph**

1. Forward the input sequence through the encoder.
2. Initialize the decoder hidden state using the encoder’s final hidden state.
3. Initialize the decoder input with the `SOS_token`.
4. Iteratively decode one token at a time:
   - Forward pass through the decoder.
   - Select the most probable token.
   - Feed the selected token as input to the next step.
5. Collect and return the generated tokens and their scores.

> **Code cell 54** — `GreedySearchDecoder` in `q1_chatbot.py` (`90nlU-80OB_Q`)

#### Evaluating Text Input

With the decoding procedure defined, we can now evaluate individual input sentences.

The `evaluate` function handles the low-level mechanics of evaluation:
it converts an input sentence into a tensor of word indices, prepares the appropriate length tensor, and runs greedy decoding to obtain the outputn sequence.

The `evaluateInput` function provides a simple interactive interface for the chatbot. It repeatedly prompts the user for input, normalizes the sentence using the same preprocessing pipeline as the training data, and prints the decoded response. The interaction continues until the user enters `"q"` or `"quit"`.

> **Code cell 56** — `evaluate & evaluateInput` in `q1_chatbot.py` (`XlnrdhjeOnBV`)

### Run Model

Finally, it is time to run our model!

Regardless of whether we want to train or test the chatbot model, we
must initialize the individual encoder and decoder models. In the
following block, we set our desired configurations, choose to start from scratch or set a checkpoint to load from, and build and initialize the models. Feel free to play with different model configurations to
optimize performance.

> **Code cell 59** — `Configure & build models` in `q1_chatbot.py` (`rVFEfeXfXo2l`)

#### Run Training

Run the following block in order to train the model.

First we set training parameters, then we initialize our optimizers, and finally we call the ``trainIters`` function to run our training
iterations.

> **Code cell 61** — `Run Training` in `q1_chatbot.py` (`UllNVty_XyH7`)

#### Run Evaluation

To chat with your model, run the following block.

### Beam Search Decoding

So far, we used **greedy decoding**, which selects the most likely next token at each step.
Greedy decoding is fast, but it may miss better full sequences because it commits to local choices.

In this task you will implement **beam search**, as discussed in class.
Beam search keeps the top-*k* partial hypotheses at each decoding step, ranked by their cumulative log-probability.

**Requirements**
- Implement `BeamSearchDecoder` similar in interface to `GreedySearchDecoder`.
- Use beam width `k` (beam size) as a configurable argument.
- Use **log-probabilities** (sum of log-probs) to score sequences.
- Stop a hypothesis when it emits `EOS_token` (you may keep completed hypotheses in a separate list).
- Return the best decoded token sequence (and optionally its scores).

> **Code cell 66** — `BeamSearchDecoder` in `q1_chatbot.py` (`BmxxhuysvMiY`)

Run the following cell and try the **same 10 prompts** with greedy vs. beam search.
Briefly comment: do you observe differences? When might beam search help, and when might it hurt?

### Understanding & Reflection Questions

Answer the following questions in your own words.  
Your answers should demonstrate conceptual understanding rather than
code-level details.

1. **Dataset Understanding**  
   What is the *Cornell Movie-Dialogs Corpus*?  
   Describe the type of data it contains and explain how it is used in
   this assignment to formulate a learning problem.

2. **Vocabulary Construction**  
   We implemented a custom `Voc` class to manage the vocabulary.  
   What object or mechanism did we use in class (Tutorials 9–10) to obtain similar functionality?  
   Compare the two approaches at a high level.

3. **Model Architecture**  
   Describe the model architecture used in this assignment *abstractly*.  
   Your answer should explain the roles of the encoder, decoder, and
   attention mechanism, without referring to specific code details.

4. **Input Representation**  
   What is the dimensionality of each input vector in the sequences fed
   into the model?  
   Which constant in the implementation determines this dimension, and what does it represent?

5. **Batch Construction**  
   How are training batches constructed in this assignment?  
   Explain how variable-length sequences are handled and why padding,
   masking, and sorting by sequence length are necessary.

6. **Packed Sequences Efficiency**  
   The function `torch.nn.utils.rnn.pack_padded_sequence` improves
   computational efficiency by removing padding tokens before passing
   sequences to the RNN.

   Given the following batch of sequences:

    ```
    [torch.tensor([10]),
    torch.tensor([1, 2, 3]),
    torch.tensor([4, 5]),
    torch.tensor([6, 7, 8, 9])]
    ```


    By what factor does `pack_padded_sequence` reduce the number of inputs
    processed by the RNN, compared to processing the padded batch directly?
    Show your reasoning.

## Question 2 — Neural Machine Translation with Sequence-to-Sequence Models (35 Points)

In this question, we turn our attention to **Neural Machine Translation (NMT)** — the task of automatically translating sentences from one natural language to another using neural networks.

Machine translation has long been a central problem in artificial intelligence and natural language processing. Early approaches relied on hand-crafted linguistic rules, followed by large-scale **statistical machine translation (SMT)** systems that modeled translation as a probabilistic inference problem over phrase tables and alignment models. While these methods achieved notable success, they required complex pipelines and extensive feature engineering.

The advent of deep learning introduced a fundamentally different paradigm: instead of explicitly modeling alignments and translation rules, we can train a neural network to **directly map a sentence in one language to a sentence in another**. This idea was popularized by the *sequence-to-sequence* framework, where an encoder network reads an input sequence and a decoder network generates an output sequence, one token at a time.

In this question, we study neural machine translation through a classical and instructive architecture: an **encoder–decoder model with recurrent neural networks**. Concretely, we will work with a **Portuguese $\to$ English** translation task, where each training example consists of a Portuguese source sentence and its corresponding English translation.


Throughout the question, we will move step by step from data representation, through model construction, to qualitative and quantitative analysis of translation behavior.

> Start by Importing Libraries:

### Data Loading & Preprocessing

The next step is to load and organize the data that will serve as the foundation for our translation model.

We work with a **Portuguese–English parallel translation dataset derived from TED Talks**, where each example consists of a spoken Portuguese sentence and its corresponding English translation. The dataset contains sentence-level alignments, making it suitable for supervised sequence-to-sequence learning.

Our dataset consists of **paired Portuguese–English sentences**, where each example contains a Portuguese source sentence and its corresponding English translation. Together, these pairs form a **parallel corpus**, which is the standard training format for neural machine translation systems.

The data spans a wide range of sentence lengths, syntactic structures, and semantic content. Some sentence pairs are short and literal, while others involve rephrasing, reordering, or stylistic adaptation between languages. This variability reflects the nature of real-world translation tasks, where a correct translation often depends on meaning rather than surface-level word alignment.

Because both the input and output are **natural language sequences of variable length**, this dataset immediately poses several practical challenges:
- sentences must be represented in a numerical form,
- different sentence lengths must be handled efficiently,
- and the model must learn when to begin and when to stop generating a translation.

Before defining any neural architecture, we therefore begin by
reformatting the raw sentence pairs into structures that can be consumed by a learning algorithm.

We start by examining a small subset of the data to understand its basic structure.

> Run the following cells to load the translation dataset:

For convenience, the dataset is loaded using **TensorFlow Datasets**.
However, all subsequent preprocessing, modeling, and training steps in
this question are implemented entirely in **PyTorch**.

We therefore begin by converting the TensorFlow tensors into standard
Python lists that can be easily manipulated and later transformed into
PyTorch tensors.

As a sanity check, we will also print a small number of paired sentences
to inspect the raw Portuguese–English data.

#### Tokenization

As discussed in class, neural networks do not operate directly on raw
text. In order to process a sentence with a neural model, we must first
convert it into a numerical representation.

The standard approach is to represent each sentence as a sequence of
**tokens**, where each token corresponds to a word drawn from a fixed
vocabulary. Each word is then mapped to a unique integer index, so that a
sentence can be viewed as a sequence of integers rather than a sequence
of strings.

In a translation setting, this process must be carried out **separately**
for the source language (Portuguese) and the target language (English),
since the two languages have distinct vocabularies and linguistic
structure.

As we have seen, practical sequence models also rely on a small number of
**special tokens** that encode structural information:
- a padding token, used to align sequences of different lengths,
- a token marking the beginning of a target sentence,
- a token marking the end of a target sentence,
- and a token representing unknown or rare words.

These tokens allow the model to distinguish between meaningful content
and structural boundaries, and will play an important role throughout
the translation pipeline.

We therefore begin by explicitly defining these special tokens and
setting up the basic machinery needed to map text sequences into
numerical form.

In this part, we implement tokenization — the machinery that converts raw text sentences into sequences of integer indices.

Specifically, you should:
- define a simple tokenization scheme,
- build separate vocabularies for Portuguese and English,
- reserve indices for special tokens (`<pad>`, `<unk>`, `<bos>`, `<eos>`),
- and implement methods for encoding sentences as index sequences and
  decoding them back to text.

Before proceeding, we perform a simple sanity check to verify that the vocabulary and encoding logic behave as expected.

In particular, we encode a sample sentence into a sequence of indices and then decode it back into text. This allows us to confirm that common words are preserved correctly and that rare or unseen words are handled in a consistent manner.

#### Length-Aware Batching (Bucketing)

As discussed in class, natural language sentences vary significantly in
length. When such sequences are grouped into mini-batches, shorter
sentences must be padded to match the length of the longest sentence in
the batch.

Excessive padding is computationally wasteful: it increases memory
usage, slows down training, and introduces artificial tokens that carry
no semantic information. This issue becomes especially pronounced when a
batch contains a mix of very short and very long sentences.

A common remedy is **bucketing**, where examples of similar sequence
lengths are grouped together into the same mini-batch. By batching
sentences with comparable lengths, we substantially reduce the amount
of padding required while preserving the efficiency benefits of
mini-batch training.

In this question, we adopt a BucketIterator-style batching strategy. We
retain full control over tokenization and vocabulary construction, while
using length-aware batching to ensure efficient training of our
sequence-to-sequence model.

Before introducing any neural model, we verify that batching behaves as
expected.

In particular, we check that:
- sequences are padded correctly,
- padding uses the `<pad>` token,
- and the reported sequence lengths match the unpadded data.

### Model Architecture

We now describe the complete neural machine translation model that we will implement in this question.

Our system follows the classical **sequence-to-sequence (Seq2Seq)** framework with attention. The model consists of an **encoder** that reads a source sentence in Portuguese and a **decoder** that generates an English translation one token at a time. An **attention mechanism** connects the two, allowing the decoder to selectively focus on different parts of the source sentence during generation.

The figure below illustrates the model at a single decoding timestep.
The encoder processes the entire source sentence and produces a sequence of hidden states. At each decoding step, the decoder computes attention weights over these encoder states, forms a context vector, and combines it with its current hidden state to predict the next target word.

In the remainder of this question, we will implement this model hierarchically, breaking it down into the following components.

![Model Architecture](https://raw.githubusercontent.com/NaamanKopty/Deep-Learning-Course/main/HW3/model_architecture.png)

#### Encoder

In this part, you will implement the **encoder**, which reads a Portuguese source sentence
and produces contextual hidden representations for each source token.

**What to define (layers):**
1. **Source embedding**
   - An embedding layer that maps token indices to vectors:
     - input: `(B, T_src)` integer token ids
     - output: `(B, T_src, E)` embeddings
   - Make sure the `<pad>` token uses `padding_idx` so it does not get trained as a normal token.

2. **Bidirectional LSTM**
   - A 1-layer bidirectional LSTM that processes the embedded sequence.
   - Use packed sequences (with `src_lens`) so the LSTM does not waste computation on padding.
   - It should output encoder hidden states:
     - `enc_hiddens`: `(B, T_src, 2H)`  (because bidirectional)

3. **Dropout**
   - Apply dropout to embeddings (and/or to the LSTM outputs) for regularization.

**Forward input:**
- `src_pad`: padded source batch of shape `(B, T_src)`
- `src_lens`: true lengths of shape `(B,)`

**Forward output:**
- `enc_hiddens`: `(B, T_src, 2H)`
- raw final states `(h_n, c_n)` from the BiLSTM:
  - each of shape `(2, B, H)` (forward + backward)

> **Code cell 99** — `EncoderBiLSTM` in `q2_nmt.py` (`vTyAkF0jo-Ue`)

#### Attention Mechanism

In this part, we implement the **attention mechanism** that connects the decoder to the encoder.

At each decoding timestep, the decoder has a hidden state `h_t` of shape `(B, H)`.
The encoder produced a sequence of hidden states `enc_hiddens` of shape `(B, T_src, 2H)`.

We compute a relevance score between `h_t` and every encoder state, normalize these scores with a softmax to obtain attention weights over the source positions, and then compute a **context vector** as a weighted sum of encoder states.

Because the encoder states have dimension `2H` while the decoder state has dimension `H`, we first project encoder states to dimension `H` so that the dot product is well-defined.

Padding positions in the source should not receive attention, so we apply a mask based on `src_lens`.

> **Code cell 102** — `DotProductAttention` in `q2_nmt.py` (`ULxOg2cHujEy`)

#### Decoder

We now implement the **decoder**, which generates the English sentence autoregressively.

During training we use **teacher forcing**:
- the decoder input at time `t` is the *ground-truth* target token at time `t`
- the model predicts the token at time `t+1`

Before decoding begins, the decoder must be provided with an **initial hidden state** and **initial cell state**. Our encoder is a *bidirectional* LSTM, so its final states
come from two directions (forward and backward). The decoder, however, is a *unidirectional* LSTM and therefore expects a single initial hidden/cell state.

To bridge this mismatch, we define a small **decoder initializer** module that:
1. Takes the encoder’s final forward and backward states,
2. Concatenates them into a `(B, 2H)` vector,
3. Projects them to `(B, H)` to obtain the decoder’s initial hidden and cell states.

Once initialized, decoding proceeds as follows:
1. Embed the input target tokens (excluding the last token).
2. Run a unidirectional LSTM to update the decoder hidden state at each timestep.
3. Use attention to compute a context vector from the encoder hidden states.
4. Combine the decoder hidden state and context vector to form an **attentional vector** that will later be mapped to vocabulary logits.

The decoder returns a sequence of attentional vectors of shape `(B, T_tgt-1, H)`.

> **Code cell 105** — `DecoderInit` in `q2_nmt.py` (`wG5tH0Wn6fLG`)

> **Code cell 106** — `Decoder` in `q2_nmt.py` (`Fty4zSN4uuZ_`)

#### Output Projection

At each decoding timestep, the decoder produces an attentional vector of shape `(B, H)`.
This vector is a continuous representation, but the task requires predicting a discrete token from the target vocabulary.

We therefore apply a learned linear transformation that maps:
- from hidden dimension `H`
- to target vocabulary size `|V_tgt|`

This produces **logits** (unnormalized scores) of shape `(B, T_tgt-1, |V_tgt|)`.
During training, these logits are used with the cross-entropy loss (while ignoring `<pad>` tokens).

> **Code cell 109** — `OutputProjection` in `q2_nmt.py` (`HIhXEk-Tu2Tt`)

#### Full Model Definition

At this stage, all individual components of the translation model have been implemented: the encoder, the decoder initialization, the decoder with attention, and the output projection.

The full translation model simply **connects these components into a single forward computation**. It does not introduce any new architectural ideas; rather, it defines how data flows through the model during training.

Concretely, the full model performs the following steps:
1. Encode the source sentence using the encoder to obtain encoder hidden states.
2. Use the final encoder states to initialize the decoder’s hidden and cell states.
3. Run the decoder with attention over the encoder states to produce a sequence of decoder representations.
4. Apply the output projection to map decoder representations to vocabulary logits.

The model’s forward method returns the unnormalized logits for all target
positions, which will later be used to compute the training loss.

> **Code cell 112** — `Seq2SeqNMT` in `q2_nmt.py` (`yRaWbKbswAiw`)

### Training

We now train our neural machine translation model end-to-end.

The model is trained for **25 epochs** using the **Adam** optimizer. The training objective is **token-level cross-entropy loss**, computed over the target sequence under **teacher forcing**. Padding tokens (`<pad>`) do not correspond to real words and are therefore ignored when computing the loss.

After each training epoch, the model is evaluated on a held-out **validation set** (without updating parameters). We record:
- the average **training loss per token**
- the average **validation loss per token**

Monitoring both quantities allows us to track learning progress and identify potential overfitting.

Finally, we plot the training and validation loss curves as a function of epoch. Both curves should appear on the same graph for comparison.

> **Code cell 115** — `Training` in `q2_nmt.py` (`anHH0EC7xs0K`)

#### BLEU Evaluation

After training is complete, we evaluate the translation quality of the model using the **BLEU (Bilingual Evaluation Understudy)** score.

BLEU is a **corpus-level** evaluation metric for machine translation. It is computed by comparing a set of model-generated translations (*hypotheses*) against ground-truth translations (*references*). BLEU measures the overlap of n-grams (typically 1- to 4-grams) between the hypotheses and references, and applies a **brevity penalty** to discourage
overly short translations.

Importantly, BLEU is **not computed during training** and is **not differentiable**. It is used purely for evaluation.

</br>
</br>

**How BLEU is computed in this question**

1. The trained model is used to **decode full translations** for each source sentence in the **test set**, using an autoregressive decoding strategy. For this part, use beam search.
2. For each test example, the generated translation is treated as the hypothesis, and the ground-truth English sentence is treated as the reference.
3. The BLEU score is computed over the entire test set (corpus-level BLEU), and the final BLEU score is reported.


**Implement a BLEU evaluation routine** that decodes translations for the test set using beam search and computes the corpus-level BLEU score against the reference translations.

> You may use your implementation of beam search from Q1.

> **Code cell 117** — `BLEU Evaluation` in `q2_nmt.py` (`Bd8Fg-MhmGAB`)

### Understanding & Reflection Questions

Answer the following questions in your own words.  
Your answers should demonstrate conceptual understanding rather than
code-level details.

1. **Parallel Corpus Understanding**  
   What is a *parallel corpus* in machine translation?  
   In this assignment, what constitutes a single training example, and why is this format appropriate for NMT?

2. **Vocabulary & Special Tokens**  
   Which special tokens are required for training and decoding (e.g., `<pad>`, `<unk>`, `<bos>`, `<eos>`)?  
   Explain the role of each token in **both** training (teacher forcing) and inference (decoding).

3. **Encoder–Decoder Interface**  
   Our encoder is a **bidirectional** LSTM while our decoder is **unidirectional**.  
   Explain why this creates a mismatch in the final states, and how we resolve it to initialize the decoder.

4. **Attention Mechanism (High-level)**  
   What problem does attention solve in neural machine translation?  
   Describe (in words) how the decoder uses attention at a single timestep to choose which source positions to focus on.

5. **Training vs. Decoding**  
   During training we use teacher forcing, but at test time the model must generate translations autoregressively.  
   Explain the difference between these two settings, and describe one potential consequence of this mismatch.

6. **BLEU Interpretation**  
   What does BLEU measure at a high level, and why is it computed at the **corpus level** rather than per sentence?  
   Briefly explain how the decoding strategy (greedy vs. beam search) can affect BLEU.
   
7. **Length Effects**  
   In practice, how does translation quality tend to change as sentence length increases?  
   Give one reason why longer sentences are harder for sequence-to-sequence models.
