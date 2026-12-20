# Day 32 — Sequence models: RNNs (recurrent neural networks), LSTMs (long short-term memory networks), and why attention was needed

> **Month 2 · Week 7 · Session 32 of 120** · ~2 hours
> **Prerequisites:** Day 22 (backpropagation, the chain rule), Day 25 (gradient checks), Day 26 (initialization and vanishing signals), Day 31 (inductive bias)
> **You will leave with:** a clear picture of how a recurrent network reads a sequence one step at a time; a measurement of *why* plain RNNs forget (the gradient shrinks by a constant factor per step); what the gates in an LSTM and a GRU change; and a reproduction of the fixed-size-vector bottleneck that motivated attention, which you will build in Month 4

## Learning objectives

- **Describe** a recurrent neural network as one function applied repeatedly with a hidden state, and **unroll** it through time.
- **Explain** vanishing and exploding gradients in terms of repeated multiplication, and show them in a measurement.
- **Describe** how the LSTM's cell state and gates, and the GRU's update gate, create a path along which gradients can survive.
- **Interpret** an experiment honestly: a model that "fails" to learn within a fixed budget has not necessarily been shown to be incapable.
- **Explain** the encoder-decoder bottleneck, and why attention was proposed to remove it.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 31 |
| 0:10–0:45 | Learn | Recurrence, BPTT, vanishing gradients, LSTM/GRU, seq2seq and the bottleneck |
| 0:45–1:45 | Build | Memory task; gradient-versus-lag probe; reverse-the-digits encoder-decoder |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What is an inductive bias? Name the two a CNN builds in.
2. `Conv2d(1, 16, 3, padding=1)` on a 28×28 image: output shape and parameter count?
3. Why does a CNN with the same parameter count as an MLP run about ten times slower?
4. Which layer of the Day 31 CNN made it sensitive to shifts, and why?

<details>
<summary>Answers</summary>

1. A restriction on the functions a model can represent, chosen to match the data. Locality and weight sharing (translation equivariance).
2. 16 × 28 × 28; 16 × (1 × 3 × 3 + 1) = 160 parameters.
3. Each convolution weight is reused at many positions, so the multiply-accumulate count is about 10× the parameter count.
4. The first fully connected layer after the flatten: it has separate weights for each spatial position.

</details>

## Learn (35 min)

### 1. Data that comes in order

A CI pipeline emits events: *checkout, restore cache, compile, test, upload*. A user session is a list of clicks. A log line is a list of tokens. In each, the **order** carries information, and the **length** varies from example to example. A fully connected network wants a fixed-size input; a CNN can slide over a sequence (a 1-D convolution), but sees only a fixed window.

A **recurrent neural network (RNN)** processes a sequence one element at a time and keeps a **hidden state** `h`, a vector that summarises everything read so far:

```text
h_t = tanh(W_x · x_t + W_h · h_(t-1) + b)
```

The same weights `W_x`, `W_h` and `b` are used at every step. This is the same idea as the CNN's weight sharing, but across *time* rather than space. The state is handed from step to step, so a sequence of any length can be processed with a fixed number of parameters.

> **Infra analogy.** An RNN is a `fold` (reduce) over the sequence: `state = step(state, element)`, with the state as an accumulator. Or a stream processor with a small, fixed-size memory: it sees each event once and must decide, at that moment, what to keep. Where the analogy breaks: the "accumulator" is a learned, lossy summary, and *what to keep* isn't coded by you; it has to be discovered by gradient descent.

To train it, **unroll** the loop through time: each step becomes a layer, with the weights shared across all of them. Backpropagation through this unrolled graph is called **backpropagation through time (BPTT)**. Nothing new is needed beyond Day 22; the chain rule just runs through many layers that all happen to share parameters.

### 2. Why plain RNNs forget: the gradient shrinks at every step

Consider how much the final state `h_T` depends on an early input `x_t`. By the chain rule, the gradient passes through every step in between, and each step contributes a factor, the Jacobian `∂h_(k+1)/∂h_k`, which for the equation above is `diag(tanh′) · W_h`. The gradient with respect to `x_t` includes the product of `T − t` of them.

A product of many similar matrices either **shrinks** exponentially (if their largest singular value is below 1) or **grows** exponentially (if above 1). These are the **vanishing gradient** and **exploding gradient** problems (Hochreiter, 1991; Bengio et al., 1994; Pascanu et al., 2013). You already met the forward-pass cousin on Day 26 (signals vanishing in a 30-layer network); here it's the *backward* pass, and the depth is the length of the sequence. Since `tanh′ ≤ 1`, the tendency for a standard RNN is to vanish.

The consequences:

- **Exploding gradients** are easy to see (the loss becomes `nan`) and easy to fix: **gradient clipping**, rescaling the gradient if its norm exceeds a threshold. We use it in every training run today (`clip_grad_norm_(..., 1.0)`).
- **Vanishing gradients** are silent. The loss just doesn't improve for anything that depends on distant inputs, and it looks like the model is "not learning". The model is usually learning the *short-range* patterns and ignoring the long-range ones.

### 3. The fix: a path that doesn't have to pass through a squashing matrix

The **long short-term memory (LSTM)** network (Hochreiter and Schmidhuber, 1997) adds a second vector, the **cell state** `c`, and updates it *additively*:

```text
c_t = f_t ⊙ c_(t-1) + i_t ⊙ g_t        h_t = o_t ⊙ tanh(c_t)
```

where `f`, `i` and `o` are three **gates**: vectors of values between 0 and 1 (outputs of sigmoids of the input and previous state) that are multiplied element-wise with other vectors.

- The **forget gate** `f` decides how much of the old cell state to keep.
- The **input gate** `i` decides how much of the new candidate `g` to write.
- The **output gate** `o` decides how much of the cell to expose as the hidden state.

The key is the term `f_t ⊙ c_(t-1)`: along the cell state, the gradient from step `t` to `t − 1` is multiplied by `f_t`, an element-wise number between 0 and 1 that the network *controls*. If the network learns to set `f ≈ 1` for a feature, the gradient along that feature passes unchanged. There's no `W_h` matrix and no `tanh′` squashing in that path. It works like a skip (residual) connection in time, and it is a *learned* one.

The **gated recurrent unit (GRU)** (Cho et al., 2014) is a simplified variant with two gates and no separate cell state. It has about three quarters of the LSTM's parameters (16,554 against 21,802 in our lab, at hidden size 64) and often performs similarly.

A practical detail: at initialization, `f ≈ sigmoid(0) = 0.5`, so the cell state is *halved* every step and a naive LSTM forgets quickly until training teaches it otherwise. A standard trick is to initialize the forget-gate bias to 1 or more, so that "remember" is the default (Jozefowicz et al., 2015). We will test this.

### 4. Sequence-to-sequence and the bottleneck

Many tasks map one sequence to another: translate a sentence, summarise a log, reverse a string. The **encoder-decoder** (or **sequence-to-sequence, seq2seq**) architecture (Sutskever et al., 2014; Cho et al., 2014) does this with two RNNs:

1. An **encoder** reads the input and ends in a final hidden state.
2. A **decoder** is initialized with that state and generates the output one token at a time, feeding each generated token back as its next input.

The decoder's *only* knowledge of the input is **one fixed-size vector**, whatever the input length. Squeezing a 5-word sentence and a 50-word sentence into the same 512 numbers means information has to be lost, and what is lost first is the beginning (the oldest, furthest from the final state). This is the **fixed-vector bottleneck**.

In 2014, Bahdanau, Cho and Bengio proposed removing it: keep *all* the encoder's hidden states, and let the decoder *look back* at them at each output step, weighting them by relevance. That mechanism is **attention**. We stop here deliberately: the idea of attention, and its implementation, belong to Month 4. Today the goal is to feel the problem it was built to solve, using an experiment where you can see it.

Two more things motivated attention and then the Transformer: an RNN has to be run *step by step* (step `t` needs step `t − 1`), so it can't exploit the parallelism of GPUs across the time dimension, and even with gates, very long dependencies stay hard.

> **In production.** RNNs and LSTMs are still used where the data is a stream and the model must be small and cheap: on-device keyword spotting, some forecasting and sensor models. For language, nearly everything has moved to Transformers. Learn the RNN for the *ideas* (state, gating, truncated backpropagation) because they recur everywhere.

## Build (60 min)

Code: [`labs/week_07/sequences.py`](../../../labs/week_07/sequences.py) and [`day_032_sequences.py`](../../../labs/week_07/day_032_sequences.py). No download is needed. The tasks are synthetic, which means we know the right answer and can control exactly how hard the problem is.

```bash
uv run python labs/week_07/day_032_sequences.py
```

About 2.5 minutes in the reference run on a shared 16-core machine, using 4 threads.

### Step 1 — A memory task: recall the first digit (20 min)

Each example is a random string of T digits (0–9). The label is the **first** digit. To answer correctly, the model must carry one digit unchanged across T − 1 distractors. Chance is 10%. Each model gets the same budget: 700 Adam steps, batch of 32, learning rate 0.01, hidden size 64, gradient clipping at 1.0, one seed.

```text
cell   T=10   T=20   T=40    params
rnn    0.63   0.33   0.33    6,058
gru    1.00   1.00   0.10    16,554
lstm   0.20   0.11   0.11    21,802
lstm1  1.00   0.10   0.11    21,802
```

(`lstm1` is an LSTM with the forget-gate bias initialized to 1. The numbers are test accuracy on 2,000 fresh strings.)

**What just happened?** Read this table carefully, because it doesn't say what the textbook headline says:

- The **GRU** solved T = 10 and T = 20 perfectly and then fell to chance at T = 40.
- The **LSTM with forget bias 1** solved T = 10 and then fell to chance at T = 20.
- The **default LSTM failed even at T = 10** (0.20) within this budget.
- The **plain RNN** did *better than chance* at all lengths (0.63, 0.33, 0.33). It isn't useless; it learned part of the task. We did not investigate how, and you should not generalise from it: with one seed, it could be luck.

So the honest summary is: **gated cells can learn longer dependencies than a plain RNN in this setup, but not reliably, and the outcome depends on initialization and the training budget**. We ran one seed and 700 steps. "Chance-level accuracy" here means the optimizer didn't escape a plateau in 700 steps, not that the architecture can't represent the solution. More steps, a curriculum (training on short strings first), or other seeds would change the table, and we did not run them. If you cite a result like this in a design review, say what you did and didn't try.

What *is* robust: the plateau at chance is the signature of the problem we're studying. The loss gives no hint about which direction improves, because the signal from the answer to the first input is tiny by the time it arrives. The next step shows this directly, without any training noise.

### Step 2 — Measure the gradient directly (15 min)

For untrained layers of each type, the script computes how much the final hidden state depends on the input at each earlier position: the mean norm of `∂h_T/∂x_t`, by **lag** (how many steps before the end the input arrived), for a sequence of length 60:

```text
mean ||d h_T / d x_t|| by lag (steps between input and the final state):
 lag        rnn        gru       lstm      lstm1
   0   2.45e+00   8.36e-01   4.02e-01   4.00e-01
   1   1.01e+00   4.31e-01   2.08e-01   2.85e-01
   5   6.72e-02   5.45e-02   2.30e-02   1.09e-01
  10   2.62e-03   4.56e-03   2.47e-03   4.34e-02
  20   5.47e-06   3.61e-05   1.86e-05   8.39e-03
  40   4.56e-11   3.57e-09   8.83e-10   2.12e-04
  59   1.02e-15   1.03e-12   1.64e-13   5.28e-06
```

**What just happened?** This is the vanishing gradient, measured:

- The plain RNN's gradient falls by about **fifteen orders of magnitude** between lag 0 and lag 59, roughly a factor of 0.5 per step. A float32 can represent that number, but a gradient that is 10⁻¹⁵ of its neighbour's contributes nothing to a weight update. The model can't learn from a dependency that far back.
- The **default LSTM and the GRU are not much better at initialization**: at lag 59, 10⁻¹³ and 10⁻¹². Gating *makes a good path available*; it doesn't guarantee that the *initial* weights use it. This is why the default LSTM above failed.
- With the forget bias set to 1, the gradient at lag 59 is about **5×10⁻⁶**, nearly ten orders of magnitude larger than the vanilla RNN's. It still decays (the forget gate starts at sigmoid(1) ≈ 0.73 per step), but much more slowly, and at lag 20 it's 8×10⁻³, which is large enough for an optimizer to use. That's consistent with `lstm1` solving T = 10 while the default LSTM didn't (consistent with, not proof of: we ran one seed).

Open `labs/week_07/output/day_032_gradient_vs_lag.png`. On a log axis, each model is a nearly straight line, and the slope is the per-step forgetting rate.

### Step 3 — The bottleneck: reverse a digit string (20 min)

The task: input `3 1 4 1 5`, output `5 1 4 1 3`. The model is a GRU encoder, a GRU decoder and *one* 128-number vector between them: the encoder's final state. The decoder is trained with **teacher forcing** (it is fed the correct previous output token during training) and evaluated by **greedy decoding** (it is fed its own previous prediction). We train a fresh model for each length, 600 steps each.

```text
 len  token acc  exact match  seconds
   4      0.987        0.969       11
   8      0.867        0.573       18
  16      0.499        0.010       30
  24      0.387        0.000       29

accuracy by output position for length 16 (position 1 = last input digit):
  0.97 0.87 0.75 0.66 0.60 0.53 0.49 0.44 0.41 0.38 0.33 0.30 0.31 0.30 0.32 0.33
```

**What just happened?** Same architecture, same budget, and the quality collapses as the string gets longer: 97% of length-4 strings were reversed perfectly, 57% of length-8 strings, 1% at length 16 and none at length 24. The per-position view for length 16 is the telling one. The first thing the decoder outputs is the *last* input digit (the most recent thing the encoder saw), and it gets that right 97% of the time. Accuracy then falls steadily to about 30% for the digits that were read first. The earliest input is the hardest to recover from the one vector, which is what the bottleneck predicts.

Two honest caveats. First, this is partly a *training budget* effect again (600 steps; a bigger state or longer training would push the curve to the right), so the experiment shows a *trend*, not a hard capacity limit. 128 floats can in principle hold 16 digits (about 53 bits) many times over. Second, the point is not that this specific model is bad, but *why* attention helps: the decoder at output position `j` wants to look directly at input position `T − j`, but without attention, it has to dig the digit out of a compressed summary. With attention, it could simply *point* at it. How the pointing is done is Month 4's subject.

Open `labs/week_07/output/day_032_reverse_by_position.png` to see the accuracy-by-position curves for all four lengths.

### Experiments to try (optional)

1. Run the memory task with three seeds for `gru` at T = 40. Does it ever escape chance?
2. Raise the budget to 2,000 steps for the default `lstm` at T = 10. Does it solve it? What does that say about Step 1's "failure"?
3. Print `gradient_vs_lag` for a *trained* model (train with `train_recaller` and expose the model) and compare with the untrained one.

## Reflect (15 min)

### Check your understanding

1. Write the update of a vanilla RNN, and say what is shared across time steps.
2. Why does the gradient with respect to an early input contain a *product* of many Jacobians? What happens to that product if each factor has a largest singular value of 0.9?
3. Gradient clipping fixes one of the two problems. Which one, and why not the other?
4. What path in an LSTM lets a gradient survive, and what controls how much survives?
5. In Step 1, the default LSTM scored 0.20 at T = 10 while the plain RNN scored 0.63. Does that show that LSTMs are worse? What would you do next?
6. What information does a seq2seq decoder *without* attention receive about the input, and why does that become a problem for long inputs?

<details>
<summary>Answers</summary>

1. `h_t = tanh(W_x x_t + W_h h_(t−1) + b)`. The same `W_x`, `W_h` and `b` are used at every step.
2. The chain rule passes through every intermediate state, and each step contributes one Jacobian. With factors of about 0.9, 0.9^59 ≈ 0.002, and if the factor is nearer 0.5 (as in our measurement), it's about 10⁻¹⁸ over 59 steps.
3. Exploding gradients: you can rescale a large gradient to a safe norm. A vanishing gradient is too small to carry *any* direction information, and scaling it up would amplify noise equally. It needs an architectural fix (gates, skip connections).
4. The cell state's additive update `c_t = f_t ⊙ c_(t−1) + ...`. The forget gate `f` (values between 0 and 1, learned) controls how much passes.
5. No. One seed, one budget, and a plateau; the initial forget gate halves the state each step. Next: more steps, more seeds, forget-gate bias initialization, a learning-rate sweep. Only then draw a conclusion.
6. Only the encoder's final hidden state, one vector of fixed size regardless of input length. Information from early tokens must survive many steps and share the same fixed capacity as everything else, so it degrades with length.

</details>

### Journal prompt

In `ml-lab/journal/day-032.md`: *"In your own words: why did the gradient shrink so fast in the plain RNN, and what does a gate change about it? Then write two sentences on how Step 1's table would change your confidence in a claim like 'LSTMs solve long-range dependencies', and what you would need to run to test it properly."*

### Study with NotebookLM

Add to your Week 7 notebook: this session, Chris Olah's [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/), the [Bahdanau et al. paper](https://arxiv.org/abs/1409.0473) (just the introduction and Figure 1) and the PyTorch [`nn.LSTM` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html).

Prompts to run:

1. "Explain how an LSTM cell state gives gradients a path through time, using a numeric example with a forget gate of 0.5 and 0.97."
2. "Why did seq2seq without attention degrade with input length? Give the argument from information capacity and the argument from optimization, and say which one the reverse-the-digits experiment supports."
3. "Create a table comparing RNN, LSTM, GRU, 1-D CNN and Transformer for sequence data: parallelism, long-range dependencies, parameters, typical uses today."

## Stretch goals (optional)

- Add a `nn.LSTM(bidirectional=True)` encoder and see whether the by-position curve flattens. Why would it?
- Feed the *reversed* input to the encoder (a classic trick). Then the first output depends on the most recent input. Does the bottleneck problem go away or just move?
- Use `torch.nn.utils.rnn.pack_padded_sequence` to batch variable-length strings without letting padding contaminate the state.
- Implement the LSTM cell by hand from the four equations and check it against `nn.LSTMCell` with `torch.allclose`.

## Further reading

- Olah, [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/): the clearest diagrams.
- Pascanu, Mikolov and Bengio, [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063): vanishing and exploding gradients, and clipping.
- Sutskever, Vinyals and Le, [Sequence to Sequence Learning with Neural Networks](https://arxiv.org/abs/1409.3215), and Bahdanau, Cho and Bengio, [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473): the problem and its fix.
- Zhang et al., [Dive into Deep Learning: recurrent neural networks](https://d2l.ai/chapter_recurrent-neural-networks/index.html).
- Next: [Day 33](day-033-embeddings-and-vector-search.md), where you turn discrete things into vectors.

## New terms

**recurrent neural network (RNN)**, **hidden state**, **unrolling**, **backpropagation through time (BPTT)**, **vanishing gradient**, **exploding gradient**, **gradient clipping**, **long short-term memory (LSTM)**, **cell state**, **gate** (forget, input, output), **gated recurrent unit (GRU)**, **sequence-to-sequence (seq2seq)**, **encoder-decoder**, **teacher forcing**, **greedy decoding**, **fixed-vector bottleneck**, **attention** (introduced; implemented in Month 4)
