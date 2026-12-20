# Day 21 — From logistic regression to neural networks: neurons, layers, activations

> **Month 2 · Week 5 · Session 21 of 120** · ~2 hours
> **Prerequisites:** Day 20 (the Month 1 capstone), Day 7 (a dense layer is `y = Wx + b`), Day 10 (logistic regression and log loss)
> **You will leave with:** a clear picture of a neural network as "logistic regression, stacked", a NumPy forward pass you wrote yourself, proof that a single neuron *is* logistic regression, and a feel for why activation functions and hidden layers exist

## Learning objectives

- **Explain** a **neuron** as a weighted sum, a bias and an **activation function**, and show that one sigmoid neuron is exactly logistic regression.
- **Compute** the forward pass and the parameter count of a **multilayer perceptron (MLP)** from its layer sizes, and predict every tensor shape.
- **Demonstrate** why a stack of linear layers without activations collapses into a single linear layer, and why a hidden layer with a non-linearity can solve XOR (exclusive or).
- **Compare** sigmoid, tanh, ReLU (Rectified Linear Unit) and GELU (Gaussian Error Linear Unit) by shape, derivative and failure mode (saturation, dead units).
- **State** what the universal approximation theorem does and does not promise.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 20 (the Month 1 capstone) |
| 0:10–0:50 | Learn | Neuron = logistic regression; layers; why activations; the activation zoo; approximation; parameters and capacity |
| 0:50–1:45 | Build | Single neuron vs scikit-learn, hand-built XOR network, activation plots, moons, parameter counting |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Day 20's model card reports results per **slice** (for example, per runner OS). Why not just report one overall number?
2. Name two items on the reproducibility checklist that would catch "it worked on my laptop" for a model.
3. In the CI (continuous integration) eval gate, why does the check compare against a *tolerance* instead of requiring `new >= old`?
4. Describe the lineage from a commit to a served prediction using the Month 1 tools.

<details>
<summary>Answers</summary>

1. A single average can hide a slice where the model is much worse (for example, Windows runners). Per-slice numbers expose that and are part of the honest description of "where the model works".
2. Any two of: locked dependencies (`uv.lock`), pinned data version (DVC), recorded seeds, recorded code commit in the MLflow run, an environment description, and a one-command rebuild proven from a fresh clone.
3. Metrics are noisy: a retrain with a different seed or a slightly different sample moves them a little. A strict `>=` would fail builds for noise. A tolerance sized from bootstrap intervals blocks real regressions and tolerates noise.
4. Git commit → DVC pins the data version → CI trains and logs a run in MLflow (with the commit tag) → the model is logged and registered as a version → the `@champion` alias points to it → the server loads `models:/name@champion`.

</details>

## Learn (40 min)

### 1. A neuron is logistic regression with a name

You already know this model. On Day 10 you wrote logistic regression: take a feature vector `x`, compute a weighted sum plus a bias, squash it with a sigmoid:

```text
z = w · x + b            (a weighted sum, called the pre-activation or logit)
p = sigmoid(z)           (a probability between 0 and 1)
```

Draw that as a picture and you have the original artificial **neuron**: inputs on the left, one weight per input, a sum, a bias, and an **activation function** (here the sigmoid) on the right. The weights and bias are the **parameters**: the numbers training adjusts. There is no more to a neuron than that. The name comes from a loose, historical analogy with biological neurons, and the analogy ends right there. Do not expect biology to explain anything else in this month.

> **Infra analogy.** A neuron is a tiny scoring rule, like an alerting rule that sums weighted signals and fires above a threshold. A neural network is a graph of thousands of such rules where the outputs of some rules are the inputs of others, and where the weights are learned from examples instead of written by an engineer. **Where the analogy breaks:** you can read an alerting rule and know why it fired. Hidden neurons rarely mean anything a human would name, which is why Day 35 spends time on evaluation tools instead of inspection.

Your Day 10 model, applied to the CI-runs data (36 input columns after one-hot encoding), is one neuron with 37 parameters (36 weights and one bias). In the lab you'll check this claim numerically: computing `sigmoid(X @ w + b)` by hand with scikit-learn's fitted coefficients reproduces `predict_proba` to about `1e-7`.

### 2. What a single neuron can't do

A single neuron's decision boundary, `w · x + b = 0`, is a straight line (a hyperplane in more dimensions). That is a strong assumption. The classic counter-example is XOR (exclusive or): the label is 1 when exactly one of two inputs is 1.

| x1 | x2 | XOR |
| --- | --- | --- |
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

No straight line separates the two 1s from the two 0s. In the lab you'll try 20,000 random single neurons and none gets all four right (the best gets three).

This isn't a toy problem. In the CI-runs data, the generator contains an interaction: *large changes that touch no tests are much riskier*. On Day 15 you found it in error analysis and **hand-engineered** a feature, `big_change_no_tests`, which lifted logistic regression from about 0.711 to about 0.724 ROC-AUC on the test set (the raw 36-column model is the first number). That is feature engineering as human-driven interaction discovery. The deep learning promise is that hidden layers can discover such interactions *themselves*. Day 24 tests that promise honestly, and the answer on this dataset will not flatter neural networks.

### 3. Stack them: layers

The fix for XOR is to put a *layer* of neurons between the inputs and the output. Each hidden neuron computes its own weighted sum and activation. The output neuron then works on those hidden values instead of the raw inputs.

```mermaid
flowchart LR
    subgraph Input["Input layer (36 features)"]
        x1[x1]
        x2[x2]
        xd[...]
    end
    subgraph Hidden["Hidden layer (64 neurons, ReLU)"]
        h1[h1]
        h2[h2]
        hn[...]
    end
    subgraph Output["Output layer (1 neuron, no activation)"]
        o[logit]
    end
    x1 --> h1 & h2 & hn
    x2 --> h1 & h2 & hn
    xd --> h1 & h2 & hn
    h1 --> o
    h2 --> o
    hn --> o
    o --> p["sigmoid → P(fail)"]
```

A layer where every neuron sees every input of the previous layer is a **dense layer** (also called a fully connected or linear layer). You met it on Day 7 as `y = Wx + b` with a weight matrix `W`. The whole layer is one matrix multiplication, so a batch of examples goes through at once. The names you'll hear:

- **Input layer:** the features. It isn't a layer of computation, just the data.
- **Hidden layers:** everything between input and output. "Hidden" because their values are not observed in the data.
- **Output layer:** produces the prediction. For binary classification, one neuron whose raw value is the **logit** (the log-odds, from Day 10).
- **Width** is the number of neurons in a layer; **depth** is the number of layers. **Deep learning** just means networks with many layers.

A network of dense layers is a **multilayer perceptron (MLP)**. ("Perceptron" is the 1950s name for a threshold neuron.) The forward pass for a network `[n_in → h1 → h2 → 1]` is:

```text
a1 = activation(X  @ W1 + b1)       X: (batch, n_in)   W1: (n_in, h1)   a1: (batch, h1)
a2 = activation(a1 @ W2 + b2)       W2: (h1, h2)                         a2: (batch, h2)
z  = a2 @ W3 + b3                   W3: (h2, 1)                          z:  (batch, 1)
```

**Parameter count.** Each dense layer with `n_in` inputs and `n_out` outputs has `n_in × n_out` weights and `n_out` biases:

```text
parameters = Σ over layers of (n_in × n_out + n_out)
```

For `[36 → 64 → 32 → 1]` that's `36×64+64 + 64×32+32 + 32×1+1 = 2,368 + 2,080 + 33 = 4,481`. Memorise this formula: Days 26 and 28 use it to estimate training memory, and Month 6 uses it to size inference.

> **In production.** Parameter count is to a model what binary size is to a service: it sets how much memory you need to *load* it, and it correlates with compute per request. A 4,481-parameter MLP is 18 KB of float32 weights and answers in microseconds. A 7-billion-parameter language model is about 14 GB in 16-bit floats. Same formula, same arithmetic.

### 4. Why the activation function is essential

Here is the most important single fact in this session. **Without an activation function between them, a stack of dense layers is just one dense layer.** Take two layers with no activation:

```text
h = x @ W1 + b1
y = h @ W2 + b2 = (x @ W1 + b1) @ W2 + b2 = x @ (W1 @ W2) + (b1 @ W2 + b2)
```

That is `x @ W' + b'` with `W' = W1 @ W2` and `b' = b1 @ W2 + b2`. Matrix multiplication is associative, so any depth of linear layers collapses into a single linear transformation (Day 7). All the extra parameters buy nothing: the lab checks this numerically with `activation="identity"`.

A non-linear activation function applied elementwise after each hidden layer breaks the collapse. It bends the space so the next layer sees something that is not just a rotated, stretched copy of the input. For XOR, a hidden layer of two ReLU units gives the output neuron a representation in which the classes *are* linearly separable. The lab builds it by hand:

```text
h1 = relu(x1 - x2)      h2 = relu(x2 - x1)      logit = 10·(h1 + h2) - 5
```

When the inputs differ, exactly one hidden unit is 1 and the logit is +5. When they match, both are 0 and the logit is −5. Nobody trained that network; it was built. Day 22 shows how training *finds* such weights automatically.

### 5. The activation zoo

An activation function takes one number and returns one number. Four are worth knowing today. Each has a derivative, which matters because Day 22's backpropagation multiplies derivatives together.

| Name | Formula | Range | Derivative | Used today for |
| --- | --- | --- | --- | --- |
| **Sigmoid** | `1 / (1 + e^-z)` | (0, 1) | `s(1 - s)`, max 0.25 | Output of a binary classifier (turn a logit into a probability); gates in LSTMs (Day 32) |
| **Tanh** | `(e^z - e^-z)/(e^z + e^-z)` | (−1, 1) | `1 - tanh²`, max 1 | Recurrent networks; some small MLPs |
| **ReLU** | `max(0, z)` | [0, ∞) | 0 for z<0, 1 for z>0 | Default hidden activation for MLPs and CNNs |
| **GELU** | `z · Φ(z)`, Φ = normal CDF | ≈(−0.17, ∞) | smooth, ≈ReLU-shaped | Default hidden activation in transformers (Month 4) |

Two failure modes recur:

**Saturation.** Sigmoid and tanh flatten out for large |z|. In the flat region the derivative is nearly zero: sigmoid's derivative at z = 6 is about 0.0025, versus a maximum of 0.25 at z = 0. Backpropagation multiplies one derivative per layer, so even in the *best* case a 10-layer sigmoid network passes back at most `0.25^10 ≈ 1e-6` of the gradient. That is the **vanishing gradient** problem, and it is the main reason networks stayed shallow until ReLU became popular. The lab prints these numbers.

**Dead ReLU.** ReLU's derivative is exactly 0 for negative inputs. If a neuron's pre-activation is negative for *every* example (a large learning-rate step can do it), its gradient is zero everywhere, and it never updates again. It is "dead". Variants such as Leaky ReLU keep a small slope for negatives. In practice, with sensible initialisation and learning rates, a fraction of dead units is tolerated. In Day 25 you'll measure the fraction of exact zeros per layer as a debugging signal.

What to use where:

- **Hidden layers:** ReLU as the default. GELU if you're copying a transformer recipe. Tanh for small recurrent cells.
- **Output layer, binary classification:** *no activation in the model*, and let the loss apply the sigmoid internally (`BCEWithLogitsLoss`, Day 24), because the combined computation is numerically stable. Apply `sigmoid` only at inference time when you need a probability.
- **Output layer, multi-class:** **softmax** turns a vector of logits into probabilities that sum to 1 (Month 4 uses it everywhere).
- **Output layer, regression:** none (a raw number).

### 6. Universal approximation, and what it doesn't say

The **universal approximation theorem** (Cybenko 1989; Hornik 1991) says that a network with *one* hidden layer and a non-linear activation, given enough hidden neurons, can approximate any continuous function on a bounded region as accurately as you like.

That sounds like a promise that networks can learn anything. Read it carefully. It says a good set of weights **exists**. It does *not* say:

- that gradient descent will **find** them,
- that "enough neurons" is a practical number (it can be astronomically large for a one-layer network),
- that the network will **generalise** from finite, noisy examples (Day 13: capacity is exactly what lets you overfit).

Depth helps in practice because some functions need exponentially fewer neurons when composed from several layers than when built flat. But "deeper is better" is an empirical observation, not a theorem you can lean on.

### 7. Capacity, and the honest version of "deep learning wins"

The number of parameters and the layer structure set the network's **model capacity**: how complicated a function it *can* represent. More capacity means more risk of overfitting (Day 13) and more cost. Neural networks earn their keep where:

1. the inputs are **unstructured** (pixels, audio, text), so there are no good hand-made features and the hierarchy of learned features matters;
2. there's a lot of data;
3. the structure of the model (convolution, attention) matches the structure of the data.

On a few thousand rows of tabular data with mostly additive effects, such as the CI-runs table, all three conditions are weak. Expect an MLP to *match* a well-tuned linear model or gradient-boosted trees, not beat them. We'll prove it on Day 24 rather than assert it. Knowing when **not** to reach for deep learning is part of the job.

## Build (55 min)

You'll recreate the session's claims in code. The reference solution is [day_021_neurons_and_layers.py](../../../labs/week_05/day_021_neurons_and_layers.py), which uses [layers.py](../../../labs/week_05/layers.py) (NumPy forward pass) and [tabular.py](../../../labs/week_05/tabular.py) (the CI data, prepared for neural networks). Try each step in your own `ml-lab` repository first.

### Step 0 — Set up (5 min)

Create `ml-lab/deep/day21.py` (percent format) and write your own versions of the helpers as you go. Month 2 needs PyTorch in your project:

```bash
uv add torch torchvision      # on Linux, add PyTorch's CPU index as this repository's pyproject.toml does
```

(In this repository everything is already installed: `uv sync` from the repository root. The snippets below import the reference helpers from `labs/`; in your own repo, substitute your own code, or copy those files.) Run the reference script once to see where you're heading:

```bash
uv run python labs/week_05/day_021_neurons_and_layers.py
```

### Step 1 — One neuron is logistic regression (10 min)

Load the data (the Month 1 time-split and preprocessing, now returning plain `float32` arrays), fit scikit-learn's logistic regression, then compute its predictions by hand:

```python
from sklearn.linear_model import LogisticRegression
from labs.week_05.layers import sigmoid
from labs.week_05.tabular import make_tabular_data

data = make_tabular_data(engineered=False)
clf = LogisticRegression(alpha=1.0, max_iter=2000).fit(data.x_train, data.y_train)
w, b = clf.coef_.ravel(), clf.intercept_[0]
p_by_hand = sigmoid(data.x_val @ w + b)
```

Expected output (approximately):

```text
features: 36; neuron parameters: 37
max |hand - sklearn| = 8.94e-08
validation ROC-AUC of the single neuron: 0.678
```

**What just happened?** `X @ w + b` followed by a sigmoid reproduces scikit-learn exactly (to float32 rounding). A trained logistic regression is a one-neuron network. The validation AUC of 0.678 is the raw-feature baseline you will try to beat all week. (Validation is the September–October months; the test set is November onwards. Validation and test are different slices of time (and different samples), so their AUCs differ by noise and drift. Never compare a validation number with a test number.)

### Step 2 — XOR: where one neuron fails (10 min)

Search for a single neuron that solves XOR by brute force, then check the hand-built hidden layer:

```python
rng = np.random.default_rng(0)
best = 0
for _ in range(20_000):
    w_, b_ = rng.normal(size=2) * 3, rng.normal() * 3
    best = max(best, int(((xor_x @ w_ + b_ > 0) == xor_y).sum()))
```

Expected output:

```text
best of 20,000 random single neurons: 3/4 correct
hand-built 2-2-1 ReLU network logits: [-5.  5.  5. -5.] -> [0 1 1 0]
hidden activations:
 [[0. 0.]
 [0. 1.]
 [1. 0.]
 [0. 0.]]
```

**What just happened?** Three out of four is the ceiling for any straight line on XOR. The hidden layer re-describes the four points: (0,0) and (1,1) both map to (0,0), so the output neuron can separate them from (0,1) and (1,0) with a threshold. A hidden layer is a **learned change of representation**. That idea returns in Day 33 (embeddings) and again throughout Month 4.

### Step 3 — Activations and saturation (10 min)

The script plots each activation and its derivative (computed with the central difference from Day 8, so you can see the derivatives without any calculus) into `labs/week_05/output/day_021_activations.png`. Open it. Then read the numbers:

```text
sigmoid'(0) = 0.250 (its maximum); sigmoid'(6) = 0.00247
best case gradient after 10 sigmoid layers: 0.25**10 = 9.54e-07
```

**What just happened?** A sigmoid layer can pass back at most a quarter of the gradient, and typically far less. Ten of them in a row leave about one millionth. Look at the ReLU derivative in the plot: it's exactly 1 for positive inputs, so it doesn't shrink gradients. That, not biology, is why ReLU won.

### Step 4 — A hidden layer on non-linear data (10 min)

Fit logistic regression and a small MLP on the two-moons dataset (two interleaved half-circles). Here scikit-learn's `MLPClassifier` is a black box that trains the network. Day 22 opens the box:

```text
two moons test accuracy: logistic 0.895, MLP(16,16) 0.975
```

Open `day_021_moons.png`. The logistic boundary is a straight line; the MLP's boundary curves around the moons. Increase `noise` in `make_moons` to 0.5 and watch the gap shrink: noise is a limit no model can beat, the same irreducible error you met in Day 13.

### Step 5 — Count parameters (5 min)

```text
          36 -> 1:      37 parameters
    36 -> 16 -> 1:     609 parameters
36 -> 64 -> 32 -> 1:   4,481 parameters
36 -> 256 -> 256 -> 1: 75,521 parameters
random-weight network, first 3 validation logits: [-0.27329928 -0.11076932  0.16768429]
(an untrained network is just a random function: validation ROC-AUC = 0.536)
```

**What just happened?** The random-weight network has a valid forward pass but knows nothing: an AUC near 0.5 is chance. Every network starts life this way; training is the process of moving from a random function to a useful one. The 36 → 16 → 1 network has 609 parameters, the same count you'll see PyTorch report on Day 23.

### Step 6 — Check the collapse yourself (5 min)

Open `labs/week_05/test_day_021_022.py` and read `test_stacked_linear_layers_collapse_without_activation`. Then run:

```bash
uv run pytest labs/week_05/test_day_021_022.py -q
```

Change `activation="identity"` to `"relu"` in your own copy of the test and confirm the assertion now fails, which is the point.

## Reflect (15 min)

### Check your understanding

1. A colleague says, "a neural network is just logistic regression with extra steps." In what precise sense are they right, and what do the extra steps add?
2. You stack ten dense layers with no activation functions. How many distinct linear functions can the network represent, compared with a single layer?
3. Why is the output layer of a binary classifier usually left without a sigmoid in the model definition?
4. A network `[20 → 128 → 64 → 10]` has how many parameters?
5. What exactly does the universal approximation theorem guarantee, and name two things it does not.
6. Why does the CI-runs table make a poor showcase for deep learning, even though it has a real interaction?

<details>
<summary>Answers</summary>

1. A single neuron with a sigmoid and log-loss training *is* logistic regression. The extra steps (hidden layers and non-linear activations) let the model learn its own intermediate features and interactions instead of having a human engineer them, at the price of more parameters, a non-convex training problem, and less interpretability.
2. The same set as one layer: any composition of linear maps is one linear map (`W1·W2·…`). The extra depth adds parameters but no expressive power; the activation functions provide the power.
3. For numerical stability and a cleaner gradient: `BCEWithLogitsLoss` fuses the sigmoid and the log into one stable computation (log-sum-exp), and a probability is only needed at inference. It also keeps the output a log-odds, which is convenient for threshold selection.
4. `20×128+128 + 128×64+64 + 64×10+10 = 2,688 + 8,256 + 650 = 11,594`.
5. It guarantees that for any continuous function on a bounded domain, a one-hidden-layer network with enough neurons and a non-linear activation *can* approximate it to any accuracy. It does not guarantee that training will find the weights, that the required width is practical, or that the result generalises beyond the training data.
6. The data is small, the signals are mostly additive in log-odds space (so a linear model is already close to the ceiling), the features are hand-made and informative, and the one interaction is easy to engineer. Those are the conditions where gradient boosting and linear models are hard to beat.

</details>

### Journal prompt

In `ml-lab/journal/day-021.md`: *"Explain, in your own words and without the word 'brain', why a neural network needs both hidden layers and activation functions. Then name one system at work whose decision logic is a hand-written scoring rule, and say what you'd need to replace it with a learned layer."*

### Study with NotebookLM

Create a **Week 5** notebook (one per week, as in Month 1). Add:

- this session file,
- the Week 2 sessions on [matrices](../../month-01-foundations/week-02-math-you-actually-need/day-007-matrices-and-transformations.md) and [gradient descent](../../month-01-foundations/week-02-math-you-actually-need/day-008-calculus-and-gradient-descent.md) (for context),
- [3Blue1Brown's neural network video series](https://www.3blue1brown.com/topics/neural-networks) (as URLs).

Prompts to run:

1. "Quiz me with five questions about why activation functions are needed, with one question whose correct answer is 'it collapses to one linear layer'."
2. "Explain the vanishing gradient problem to someone who maintains load balancers, using the idea of many lossy network hops in a row."
3. "Give me three examples where a neural network is the wrong tool and three where it's the right one, with the reason in one sentence each."

## Stretch goals (optional)

- Add a `leaky_relu` and a `softplus` activation to `layers.py`, plot them with their derivatives, and add a test comparing them with `torch.nn.functional`.
- Construct, by hand, a `[2 → 3 → 1]` ReLU network that classifies the points inside a triangle. Check it with `mlp_forward`.
- Count the parameters of `[43 → 64 → 32 → 1]` (the engineered-feature input size) and compute how many bytes the float32 weights occupy.

## Further reading

- 3Blue1Brown, [Neural networks](https://www.3blue1brown.com/topics/neural-networks): the best visual introduction to neurons, layers and backpropagation.
- M. Nielsen, [Neural Networks and Deep Learning, chapter 4: a visual proof that neural nets can compute any function](http://neuralnetworksanddeeplearning.com/chap4.html).
- K. Hornik, M. Stinchcombe, H. White, [Multilayer feedforward networks are universal approximators](https://www.sciencedirect.com/science/article/abs/pii/0893608089900208) (Neural Networks, 1989).
- A. Zhang et al., [Dive into Deep Learning, section 5.1: Multilayer Perceptrons](https://d2l.ai/chapter_multilayer-perceptrons/mlp.html).
- D. Hendrycks and K. Gimpel, [Gaussian Error Linear Units (GELUs)](https://arxiv.org/abs/1606.08415) (2016).

## New terms

neuron, parameter count, hidden layer, input layer, output layer, width and depth, dense layer (fully connected layer), activation function, sigmoid, tanh, ReLU (Rectified Linear Unit), GELU (Gaussian Error Linear Unit), softmax, saturation, vanishing gradient, dead ReLU, universal approximation theorem, model capacity, multilayer perceptron (MLP), deep learning
