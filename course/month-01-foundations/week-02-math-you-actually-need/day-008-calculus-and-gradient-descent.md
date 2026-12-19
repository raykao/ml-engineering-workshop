# Day 8 — Calculus for ML: gradients and gradient descent

> **Month 1 · Week 2 · Session 8 of 120** · ~2 hours
> **Prerequisites:** Day 7 (a model is a function with parameters: $\mathbf{y} = W\mathbf{x} + \mathbf{b}$) and Day 6 (vectors, norms)
> **You will leave with:** gradient descent written from scratch, a gradient checker, and plots showing it converge, oscillate, zigzag and diverge for different learning rates.

## Learning objectives

- **Explain** a derivative as a slope and a sensitivity, and a gradient as the direction of steepest ascent.
- **Compute** derivatives and partial derivatives of simple functions by hand, and check them numerically with finite differences.
- **Apply** the chain rule on a small computational graph, the idea behind backpropagation.
- **Implement** gradient descent and **diagnose** a learning rate that is too small, well chosen or too large from its trajectory.
- **Compare** full-batch, mini-batch and stochastic gradient descent, and describe what saddle points and local minima mean for training.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 7 |
| 0:10–0:50 | Learn | Derivatives, gradients, the chain rule, gradient descent, learning rates, SGD |
| 0:50–1:45 | Build | Gradient descent in 1D and 2D, gradient checking, chain rule, mini-batches |
| 1:45–2:00 | Reflect | Check your understanding, journal, NotebookLM |

## Warm-up (10 min)

1. `X` has shape `(32, 11)` and a dense layer's weight `W` has shape `(16, 11)` (PyTorch
   convention). Write the expression for the layer's output and give its shape.
2. Why does a network need an activation function between its dense layers?
3. Roughly how many FLOPs (floating-point operations) does multiplying a `(1000, 500)` matrix by a
   `(500, 200)` matrix take?
4. Yesterday's 2-layer network produced "meaningless" scores. What was missing?

<details>
<summary>Answers</summary>

1. `X @ W.T + b`, with shape `(32, 16)`.
2. Without one, stacked linear layers collapse into a single linear layer ($W_2 W_1$ is one
   matrix), so depth adds nothing. A non-linearity such as ReLU lets the network bend.
3. $2 \times 1000 \times 500 \times 200 = 200$ million FLOPs.
4. Training. The weights were random. Today is about the procedure that turns random weights into
   useful ones: compute how the error changes as each weight changes, and nudge each weight
   downhill.

</details>

## Learn (40 min)

### The problem today solves

A model is a function with knobs: the parameters. Yesterday's tiny network had 209 of them; GPT-class
models have billions. **Training** means turning those knobs until the model's predictions are
good. To make "good" precise, you define a **loss function**: a single number that measures how
wrong the model is on the training data. Zero means perfect, and bigger is worse. Day 10 covers the
standard choices, mean squared error and log loss. For today, a loss is just a function $L(\theta)$
of the parameters $\theta$ (theta) that you want to make small.

So training is **optimization**: find the parameters that minimize the loss. With billions of
parameters you can't try every combination. What you *can* do is ask, at the current setting,
"which way is downhill, and how steep is it?", take a small step that way, and repeat. Calculus
answers the "which way" question. That's the whole reason ML engineers need calculus, and it's a
small slice of what you did at university.

> **Infra analogy.** Gradient descent is a control loop, like a Horizontal Pod Autoscaler: measure
> an error signal, nudge the knobs to reduce it, repeat until stable. A step size too big makes the
> system oscillate or run away (flapping); too small and it never catches up. **Where it breaks:**
> an autoscaler only knows "too high/too low" for one knob. Gradient descent knows *exactly* how
> sensitive the loss is to each of millions of knobs at once, and moves them all together.

For visual intuition, watch 3Blue1Brown's
[*Essence of calculus*](https://www.3blue1brown.com/topics/calculus) chapters 1–4, and the
[gradient descent](https://www.3blue1brown.com/lessons/gradient-descent) lesson from the
*Neural networks* series.

### 1. The derivative: slope and sensitivity

Take $f(x) = x^2$ at $x = 3$, where $f(3) = 9$. Nudge the input by a tiny amount and watch the
output:

| $x$ | $f(x)$ | change in $f$ ÷ change in $x$ |
| --- | --- | --- |
| 3.0 | 9.0 | — |
| 3.1 | 9.61 | $0.61 / 0.1 = 6.1$ |
| 3.001 | 9.006001 | $0.006001 / 0.001 = 6.001$ |

As the nudge shrinks, the ratio settles on **6**. That limiting ratio is the **derivative** of $f$
at 3:

$$f'(x) = \frac{df}{dx} = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}$$

*Read it as:* "the derivative is how much the output changes per unit change in the input, for a
vanishingly small change." Geometrically it's the **slope** of the tangent line, the straight line
that just touches the curve at that point.

The ML reading is the important one: **the derivative is a sensitivity.** If $f'(3) = 6$, then
nudging $x$ up by a small $\epsilon$ moves $f$ up by about $6\epsilon$. If the derivative is
negative, increasing $x$ *decreases* $f$. If it's zero, you're at a flat spot: possibly a minimum.

You only need a handful of rules, and you rarely do them by hand, because PyTorch's automatic
differentiation does it for you (Day 22):

| Function | Derivative | Example |
| --- | --- | --- |
| $c$ (constant) | $0$ | $\frac{d}{dx} 5 = 0$ |
| $x^n$ | $n x^{n-1}$ | $\frac{d}{dx} x^2 = 2x$ |
| $c \cdot g(x)$ | $c \cdot g'(x)$ | $\frac{d}{dx} 10x^2 = 20x$ |
| $g(x) + h(x)$ | $g'(x) + h'(x)$ | $\frac{d}{dx}(x^2 + 3x) = 2x + 3$ |
| $e^x$ | $e^x$ | |
| $\ln x$ | $1/x$ | |
| $\sigma(x) = \frac{1}{1+e^{-x}}$ | $\sigma(x)(1 - \sigma(x))$ | sigmoid, from Day 7 |

**By hand:** $f(x) = (x - 3)^2 + 1$ has $f'(x) = 2(x - 3)$. At $x = -4$ the slope is $-14$: steeply
downhill to the right. At $x = 3$ it's $0$: the bottom of the bowl.

### 2. Numerical vs analytic derivatives

The definition suggests a way to *estimate* a derivative without any calculus: pick a small $h$
and compute the ratio. The symmetric version, the **central difference**, is much more accurate:

$$f'(x) \approx \frac{f(x + h) - f(x - h)}{2h}$$

*Read it as:* "step a little each way, and divide the rise by the run."

In the lab you'll see that for $f(x) = x^2$ at $x = 3$ the forward difference with $h = 0.1$ gives
6.1, while the central difference gives 6.0 exactly. You'll also see that making $h$ *too* small
backfires. At $h = 10^{-12}$ both give about 6.0005, because floating-point round-off swamps the
tiny difference. Somewhere around $h = 10^{-5}$ is the sweet spot for float64.

| Approach | How | Pros | Cons |
| --- | --- | --- | --- |
| **Analytic** | Derive the formula by hand | Exact, fast | Error-prone for big models |
| **Numerical** (finite differences) | Nudge each parameter, re-evaluate | Needs no math | 2 evaluations *per parameter*, approximate |
| **Automatic differentiation** (Day 22) | Software applies the chain rule | Exact *and* automatic | Needs a framework (PyTorch) |

Numerical derivatives are far too slow for training: 2 billion forward passes per step for a
1-billion-parameter model. But they're perfect for **gradient checking**: verifying a hand-written
or custom gradient on a small example. If your analytic and numerical gradients disagree, your
math (or code) is wrong. You'll catch a deliberately planted bug this way in the lab.

### 3. Many inputs: partial derivatives and the gradient

Losses depend on many parameters. For a function of two variables, say

$$f(x, y) = x^2 + 10y^2,$$

ask the sensitivity question one variable at a time, holding the others fixed. That's a **partial
derivative**:

$$\frac{\partial f}{\partial x} = 2x, \qquad \frac{\partial f}{\partial y} = 20y$$

*Read it as:* "if I nudge only $x$, $f$ changes at rate $2x$; if I nudge only $y$, it changes at
rate $20y$." The curly $\partial$ just signals "partial: the other variables are frozen".

Stack all the partial derivatives into a vector and you get the **gradient**:

$$\nabla f(x, y) = \begin{pmatrix} \partial f / \partial x \\ \partial f / \partial y \end{pmatrix} = \begin{pmatrix} 2x \\ 20y \end{pmatrix}$$

*Read it as:* "the gradient ('nabla f') is the vector of sensitivities, one per input."

**By hand:** at the point $(-4, 1.5)$ the gradient is $(2 \cdot -4,\; 20 \cdot 1.5) = (-8, 30)$.

The gradient has a beautiful geometric meaning. **It points in the direction of steepest ascent**,
and its length (yesterday's L2 norm) is how steep that is. Picture $f$ as a landscape and draw its
contour lines, as on a hiking map. The gradient always points straight uphill, perpendicular to the
contour through your position. So $-\nabla f$ points straight *downhill*.

> **The foggy mountain.** You're on a mountainside in thick fog and want to reach the valley. You
> can't see the valley, but you can feel the slope under your feet. Feel which way is steepest
> downhill, take a step, and repeat. That's gradient descent. The fog is the point: you never see
> the whole loss landscape, only the local slope.

For a model, the "landscape" lives in a space with one axis per parameter, 209 dimensions for
yesterday's network. You can't picture it, but the 2D intuition carries over exactly.

### 4. Gradient descent

The algorithm is one line, repeated:

$$\theta_{t+1} = \theta_t - \eta \, \nabla L(\theta_t)$$

*Read it as:* "new parameters = old parameters minus a small multiple of the gradient." The
multiplier $\eta$ (eta) is the **learning rate**: how big a step to take.

The minus sign makes it **descent**: you step against the gradient, downhill. The step is
automatically big where the slope is steep and small where it's gentle, so it slows down as it
approaches a minimum, where the gradient approaches zero.

**By hand.** Minimize $f(x) = (x - 3)^2 + 1$ starting at $x_0 = -4$ with $\eta = 0.1$. The gradient
is $f'(x) = 2(x - 3)$.

- Step 1: $f'(-4) = -14$, so $x_1 = -4 - 0.1 \times (-14) = -2.6$.
- Step 2: $f'(-2.6) = -11.2$, so $x_2 = -2.6 + 1.12 = -1.48$.
- Step 3: $f'(-1.48) = -8.96$, so $x_3 = -0.584$.

Each step moves you closer to 3 and the steps get shorter. In fact, the distance to the minimum
gets multiplied by exactly $(1 - 2\eta) = 0.8$ each step: 7, 5.6, 4.48, 3.584… After 30 steps
you're at about 2.991.

### 5. The learning rate decides everything

That multiplier $(1 - 2\eta)$ tells the whole story for this bowl. The lab plots each case:

| $\eta$ | Factor $1 - 2\eta$ | Behaviour | $x$ after 30 steps (target 3) |
| --- | --- | --- | --- |
| 0.01 | +0.98 | **Too small:** crawls | −0.82 |
| 0.1 | +0.80 | **Good:** smooth, steady | 2.991 |
| 0.5 | 0.00 | **Perfect for this bowl:** one step | 3.000 |
| 0.9 | −0.80 | **Oscillates:** overshoots each step, still converges | 2.991 |
| 1.05 | −1.10 | **Diverges:** each overshoot is bigger | −119 |

**Convergence** means settling at the minimum. **Divergence** means the iterates run off to
infinity; in a real training run that shows up as a loss of `inf` or `NaN` (Not a Number). Note
the subtle one: $\eta = 0.9$ converges exactly as fast as $\eta = 0.1$, but by bouncing from side to
side. In real training, oscillating loss curves are a hint that the learning rate is near its limit.

The maximum safe learning rate depends on the *curvature* (how sharply the slope changes). Now look
at the elongated 2D bowl $f(x, y) = x^2 + 10y^2$. It's 10 times steeper in $y$ than in $x$:

- The steep $y$ direction is stable only if $\eta < 2/20 = 0.1$.
- The gentle $x$ direction would happily take $\eta$ close to 1.
- One learning rate has to serve both. It's capped by the steepest direction, so progress along the
  gentle direction is slow.

The result is the classic **zigzag**: the path bounces across the narrow valley while creeping along
it. In the lab, $\eta = 0.095$ zigzags violently but converges; $\eta = 0.102$ diverges; and
$\eta = 0.01$ is stable but still hasn't arrived after 200 steps.

This is why **feature scaling** matters so much for training. Features with wildly different scales
create exactly this elongated, **ill-conditioned** loss surface. Standardizing them (Day 6) makes the
bowl rounder, so one learning rate suits every direction. You'll measure the effect on real
regressions on Day 10. It's also why optimizers like **momentum** and **Adam** exist: they adapt the
effective step per direction (Day 24, Day 26).

> **In production.** The learning rate is almost always the first **hyperparameter** you tune. A
> hyperparameter is a setting *you* choose, rather than one the model learns. A loss that suddenly
> becomes `NaN` mid-training is usually divergence. The fixes are a lower learning rate, a
> learning-rate warm-up, or *gradient clipping* (capping the gradient's norm). You'll use all three
> in Month 2, and every large-model training run uses them.

### 6. The chain rule and the computational graph

Models are compositions: a dense layer feeds an activation, which feeds another layer, which feeds
the loss. To get the gradient of the loss with respect to a weight deep inside, you need the
**chain rule**: *the sensitivity of a chain is the product of the sensitivities of its links.*

$$\frac{dL}{dw} = \frac{dL}{dp} \cdot \frac{dp}{dz} \cdot \frac{dz}{dw}$$

*Read it as:* "how much $L$ moves per unit of $w$ equals how much $L$ moves per unit of $p$, times
how much $p$ moves per unit of $z$, times how much $z$ moves per unit of $w$." Think of gears:
if gear A turns gear B 3× as fast, and B turns C 2× as fast, then A turns C 6× as fast.

Draw the model as a **computational graph**: each node is one simple operation. Take a single
neuron with a sigmoid output and a squared-error loss, on one example with input $x = 2$ and label
$y = 1$, and current parameters $w = 0.5$, $b = -1$:

```mermaid
flowchart LR
    w["w = 0.5"] --> mul(("×"))
    x["x = 2"] --> mul
    mul --> add(("+"))
    b["b = −1"] --> add
    add -->|"z = 0"| sig(("σ"))
    sig -->|"p = 0.5"| loss(("(p − y)²"))
    y["y = 1"] --> loss
    loss --> L["L = 0.25"]
```

**Forward pass** (left to right): $z = wx + b = 0$, then $p = \sigma(0) = 0.5$, then
$L = (0.5 - 1)^2 = 0.25$.

**Backward pass** (right to left), one local derivative per node:

- $\frac{dL}{dp} = 2(p - y) = -1$
- $\frac{dp}{dz} = \sigma(z)(1 - \sigma(z)) = 0.25$
- $\frac{dz}{dw} = x = 2$

Multiply them together: $\frac{dL}{dw} = -1 \times 0.25 \times 2 = -0.5$. The gradient is negative,
so increasing $w$ *decreases* the loss, and gradient descent will increase $w$. That makes sense:
the model predicted 0.5 for a true label of 1, so it should push the score up.

That right-to-left sweep, reusing values saved from the forward pass and multiplying local
derivatives, is **backpropagation**. It's nothing more than the chain rule organized efficiently.
For a network with a billion weights, one backward pass computes all billion partial derivatives
for roughly the cost of two forward passes. On Day 22 you'll build a tiny engine that does this
automatically for any graph. That's what PyTorch's `loss.backward()` does.

### 7. Minima, saddle points and convexity

Gradient descent stops wherever the gradient is (near) zero. That isn't always where you want it:

- A **global minimum** is the lowest point anywhere.
- A **local minimum** is lowest in its neighbourhood but not overall: a mountain lake rather than
  the sea.
- A **saddle point** is flat, but goes up in some directions and down in others, like a horse
  saddle or a mountain pass. $h(x, y) = x^2 - y^2$ at the origin is the textbook example.

A **convex** function is bowl-shaped everywhere: any local minimum is the global one, and gradient
descent with a sensible learning rate will find it. Good news: linear regression with squared error
and logistic regression with log loss are both convex. Your Day 10 implementations will reach the
same answer as scikit-learn, every time.

Neural networks are *not* convex. Their loss surfaces have countless minima and saddle points. In
practice, in very high dimensions, poor local minima turn out to be less of a problem than you'd
fear. Most flat points are saddles (it's unlikely that *every* one of a billion directions curves
upwards), and the noise in stochastic gradient descent (next section) helps you slide off them. The
lab shows a gradient descent run that starts exactly on the ridge of a saddle and gets stuck. A
nudge of 0.001 lets it escape.

### 8. Stochastic and mini-batch gradient descent

A training loss is an average over all $N$ training examples:

$$L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \ell_i(\theta), \qquad \nabla L(\theta) = \frac{1}{N} \sum_{i=1}^{N} \nabla \ell_i(\theta)$$

*Read it as:* "the total loss is the average of per-example losses $\ell_i$, so its gradient is the
average of per-example gradients."

Computing the exact gradient means a pass over *all* the data for *every* step, which is hopeless
for millions of examples. Instead, estimate the gradient from a small random sample:

- **Full-batch gradient descent:** all $N$ examples per step. Exact gradient, slow steps.
- **Stochastic gradient descent (SGD):** strictly, one example per step. A very noisy estimate, but
  very cheap steps.
- **Mini-batch gradient descent:** a random **mini-batch** of, say, 32–1,024 examples per step.
  The standard everywhere. People say "SGD" for this too.

One full pass over the training data is an **epoch**. With $N = 1000$ and a batch size of 32, an
epoch is 32 update steps (the last batch is smaller); with full-batch descent it's one.

In the lab you'll fit one weight $w$ to data generated with $w = 2.5$, for 5 epochs at the same
learning rate:

| Batch size | Updates in 5 epochs | Final $w$ | Behaviour |
| --- | --- | --- | --- |
| 1,000 (full) | 5 | 1.000 | Smooth but barely started |
| 32 | 160 | 2.526 | Fast, fairly smooth |
| 1 | 5,000 | 2.408 | Fast, but noisy: it jitters around the answer |

Mini-batches win because many cheap, slightly noisy steps beat a few perfect ones. A mini-batch
of 32 also maps neatly onto yesterday's batched matrix multiply. **Batch size** becomes a
hyperparameter that trades gradient noise against hardware efficiency and memory (Day 26, Day 28).

> **In production.** Every deep learning training loop you'll write (Day 24 onwards) is this
> section in code: shuffle the data, cut it into mini-batches, then for each batch run the forward
> pass, compute the loss, call `loss.backward()` and `optimizer.step()`. The loss curves you'll
> watch in MLflow are a plot of $L(\theta_t)$ over steps. Their shape tells you whether your
> learning rate is too small, about right or too big, exactly like today's plots.

## Build (55 min)

You'll implement gradient descent from scratch, run it on 1D and 2D functions with several
learning rates, plot the trajectories, verify gradients numerically, and compare batch sizes.

**Reference solution:**
[`labs/week_02/day_008_gradient_descent.py`](../../../labs/week_02/day_008_gradient_descent.py),
with helpers in [`labs/week_02/gradients.py`](../../../labs/week_02/gradients.py) and tests in
[`labs/week_02/test_gradients.py`](../../../labs/week_02/test_gradients.py). Figures go to
`labs/week_02/output/`.

### Step 1 — Numerical derivatives and the choice of h (8 min)

Write `numerical_derivative(f, x, h=1e-5)` using the central difference. Print the forward and
central differences of $f(x) = x^2$ at $x = 3$ for several values of $h$:

```python
def numerical_derivative(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)
```

Expected:

```text
       h   forward diff   central diff
   1e-01   6.1000000000   6.0000000000
   1e-03   6.0010000000   6.0000000000
   1e-05   6.0000100000   6.0000000000
   1e-08   5.9999999635   5.9999999635
   1e-12   6.0005334035   6.0005334035
```

**What just happened?** The forward difference's error is proportional to $h$ (0.1, 0.001, …). The
central difference is exact for a parabola, because its error depends on the third derivative, which
is zero here. Below about $10^{-8}$ both degrade: $f(3+h)$ and $f(3)$ agree in almost every digit,
and subtracting them throws the precision away (*catastrophic cancellation*).

### Step 2 — Write gradient descent (7 min)

Write a general-purpose function that takes a gradient function, a starting point, a learning rate
and a number of steps, and returns the whole **trajectory** so you can plot it. Stop early if the
values blow up:

```python
def gradient_descent(grad_fn, x0, lr, n_steps, max_abs=1e6):
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    path = [x.copy()]
    for _ in range(n_steps):
        x = x - lr * np.atleast_1d(grad_fn(x))
        path.append(x.copy())
        if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > max_abs:
            break                                   # diverged
    return np.array(path)                           # shape (steps_taken + 1, dim)
```

Check it against your hand calculation: one step from $-4$ with $\eta = 0.1$ on
$f'(x) = 2(x-3)$ must give $-2.6$.

### Step 3 — 1D: five learning rates (10 min)

Run 30 steps from $x_0 = -4$ on $f(x) = (x - 3)^2 + 1$ for $\eta \in \{0.01, 0.1, 0.5, 0.9, 1.05\}$.
Expected:

```text
lr=0.01  factor (1-2lr)=+0.98  x after 30 steps =    -0.8184  f =    15.5801
lr=0.1   factor (1-2lr)=+0.80  x after 30 steps =     2.9913  f =     1.0001
lr=0.5   factor (1-2lr)=+0.00  x after 30 steps =     3.0000  f =     1.0000
lr=0.9   factor (1-2lr)=-0.80  x after 30 steps =     2.9913  f =     1.0001
lr=1.05  factor (1-2lr)=-1.10  x after 30 steps =  -119.1458  f = 14920.6003
```

Plot two panels: the first 12 steps drawn on top of the curve, and $|x_t - 3|$ against the step
number on a log scale. Open `output/day008_gd_1d.png`.

**What just happened?** On the log-scale panel, convergent runs are straight lines sloping down,
because the error shrinks by a constant factor per step (*linear convergence*). The divergent run
slopes up. The 0.1 and 0.9 lines lie exactly on top of each other: same speed, but one creeps while
the other bounces. The 0.5 run drops to zero in one step, because for this particular parabola it's
exactly the right step. You'll never be that lucky in real training.

### Step 4 — 2D: the elongated bowl (10 min)

Run 200 steps from $(-4, 1.5)$ on $f(x, y) = x^2 + 10y^2$ (gradient $(2x, 20y)$) for
$\eta \in \{0.01, 0.05, 0.095, 0.102\}$. Plot the first 40 steps of each on contour lines
(`plt.contour`). Expected:

```text
lr=0.01   final f =     0.004949   steps to f<1e-6: None
lr=0.05   final f =    7.964e-18   steps to f<1e-6: 79
lr=0.095  final f =     1.12e-17   steps to f<1e-6: 81
lr=0.102  final f =    1.464e+08   steps to f<1e-6: None
```

Open `output/day008_gd_2d.png`.

**What just happened?**

- $\eta = 0.01$ is safe, but after 200 steps it's still crawling along the flat $x$ direction.
- $\eta = 0.05$ is exactly $1/20$, which kills the $y$ error in one step (just like 0.5 did in 1D).
  The path drops to the valley floor, then walks along it.
- $\eta = 0.095$ is near the limit, so the path zigzags across the valley. It still converges in
  about the same number of steps, because the slow $x$ direction is the real bottleneck.
- $\eta = 0.102$ crosses the $2/20$ limit for $y$, and the zigzag grows without bound.

Notice that you can't speed up the $x$ direction without blowing up $y$. That's ill-conditioning,
and it's why you standardize features before gradient-based training.

### Step 5 — Gradient checking (7 min)

Write `numerical_gradient(f, x)`, which applies the central difference to each coordinate in turn,
and `relative_error(a, b)` = max of $|a - b| / (|a| + |b|)$. Check the analytic gradient of
$g(w) = \sin(w_0)\,w_1^2 + e^{0.5 w_0}$:

$$\frac{\partial g}{\partial w_0} = \cos(w_0)\,w_1^2 + 0.5\,e^{0.5 w_0}, \qquad \frac{\partial g}{\partial w_1} = 2\sin(w_0)\,w_1$$

Then check a buggy version that forgets the factor 2. Expected:

```text
analytic : [ 2.00211707 -1.67496599]
numerical: [ 2.00211707 -1.67496599]
relative error: 7.2e-12  (< 1e-7 means they agree)
buggy relative error: 3.3e-01  (bug caught)
```

**What just happened?** A relative error around $10^{-7}$ or smaller means the gradients agree. A
bug shows up as an error many orders of magnitude larger. This is how you test a hand-written
gradient (Day 10), a custom PyTorch operation, or your own autograd engine (Day 22).

### Step 6 — The chain rule, by hand and checked (5 min)

Code the forward and backward passes for the one-neuron graph from section 6 ($x = 2$, $y = 1$,
$w = 0.5$, $b = -1$), and compare with `numerical_derivative` applied to $L$ as a function of $w$:

```text
forward : z = 0.0000, p = 0.5000, L = 0.2500
backward: dL/dp = -1.0000, dp/dz = 0.2500, dz/dw = 2.0000
chain rule dL/dw = -0.500000
numerical  dL/dw = -0.500000
```

Try changing $w$ to 2.0 and predict the sign of $dL/dw$ before you run it.

### Step 7 — Get stuck on a saddle (3 min)

Run gradient descent on $h(x, y) = x^2 - y^2$ (gradient $(2x, -2y)$) with $\eta = 0.1$, starting at
$(1, 0)$ and at $(1, 0.001)$:

```text
start y=0.0    -> after 40 steps x=0.00013, y=0.0000
start y=0.001  -> after 40 steps x=0.00013, y=1.4698
```

**What just happened?** Starting exactly on the ridge, the $y$ gradient is zero forever, so the
run slides into the saddle and stops: the gradient there is zero, yet it isn't a minimum. A tiny
perturbation grows by a factor of $1 + 2\eta = 1.2$ per step and escapes. In real training, the
noise from mini-batches provides those nudges for free.

### Step 8 — Full-batch vs mini-batch vs SGD (5 min)

Generate 1,000 points with $y = 2.5x + \text{noise}$ and fit the single weight $w$ by minimizing
the mean squared error (MSE), using the gradient $\frac{2}{|B|}\sum_{i \in B} (w x_i - y_i)\,x_i$ over each batch $B$.
Shuffle each epoch and run 5 epochs with $\eta = 0.05$ for batch sizes 1,000, 32 and 1:

```python
for _ in range(epochs):
    order = rng.permutation(N)
    for start in range(0, N, batch_size):
        idx = order[start:start + batch_size]
        grad = 2 * np.mean((w * xs[idx] - ys[idx]) * xs[idx])
        w -= lr * grad
```

Expected:

```text
batch=1000  updates=5     final w=1.000  final loss=2.5024
batch=32    updates=160   final w=2.526  final loss=0.2606
batch=1     updates=5000  final w=2.408  final loss=0.2751
```

Open `output/day008_minibatch.png`, which plots full-data MSE against epochs.

**What just happened?** All three runs saw every example 5 times. Full-batch descent took 5 careful
steps and is less than halfway there. Batch size 1 got close almost immediately but never settles:
its loss jitters because each step chases a single noisy point. Batch size 32 gets the best of
both. With a fixed number of epochs, more updates usually wins. That's why mini-batches are
universal.

### Step 9 — Test it (2 min)

```bash
uv run pytest labs/week_02/test_gradients.py -q
```

Expected: `7 passed`. The tests cover the numerical derivative, gradient checking (including catching
a wrong gradient), one exact descent step, convergence, early stopping on divergence, and the
2D learning-rate limit ($\eta = 0.09$ converges and $\eta = 0.11$ diverges).

Run the full reference lab with `uv run python labs/week_02/day_008_gradient_descent.py`. It takes
about 2 seconds and saves three figures.

## Reflect (15 min)

### Check your understanding

1. $f(x) = 3x^2 - 12x$. Find $f'(x)$, the $x$ where the minimum is, and one gradient descent step
   from $x = 0$ with $\eta = 0.1$.
2. What does the gradient vector tell you, in terms of direction and length? Why does gradient
   descent subtract it?
3. Your training loss goes 0.69, 0.52, 0.81, 3.4, 47, `NaN`. What happened, and what are two things
   you'd try?
4. Using the chain rule, find $\frac{dL}{dw}$ for $L = (wx - y)^2$.
5. Why is numerical differentiation useful for testing but useless for training a large model?
6. A colleague says "we used full-batch gradient descent so our gradients are exact, therefore our
   training is better." Give two reasons that's not necessarily true.

<details>
<summary>Answers</summary>

1. $f'(x) = 6x - 12$, which is zero at $x = 2$ (the minimum). From $x = 0$: $f'(0) = -12$, so
   $x_1 = 0 - 0.1 \times (-12) = 1.2$.
2. It points in the direction of steepest increase, and its length is how steep that increase is.
   We want to *decrease* the loss, so we step in the opposite direction, $-\nabla L$.
3. Divergence: the learning rate is too large (the first drop was fine; then the steps overshot
   and grew). Try a smaller learning rate, a learning-rate warm-up, gradient clipping, and checking
   the inputs are standardized.
4. Let $u = wx - y$, so $L = u^2$. Then $\frac{dL}{du} = 2u$ and $\frac{du}{dw} = x$, so
   $\frac{dL}{dw} = 2(wx - y)\,x$. This is exactly the gradient used in Step 8.
5. It costs two loss evaluations per parameter per step, which is billions of forward passes for a
   big model. For testing you only check a few parameters on a tiny example, where cost doesn't
   matter and its independence from your analytic math is the point.
6. Any two: each exact step costs a pass over all the data, so you get far fewer updates for the same
   compute; mini-batch noise helps escape saddle points; full batches may not fit in memory; and
   for non-convex models, "exact gradient" doesn't mean "better minimum".

</details>

### Journal prompt

Think of a time you tuned a feedback loop: an autoscaler, a retry/backoff policy, a rate limiter or
a deployment canary. How did you choose the step size or aggressiveness? What did "too large a
learning rate" look like in that system, and how did you detect it? What would a "loss curve" be for
it?

### Study with NotebookLM

Add these sources to your Week 2 notebook:

- this session file,
- 3Blue1Brown's [gradient descent](https://www.3blue1brown.com/lessons/gradient-descent) and
  [backpropagation calculus](https://www.3blue1brown.com/lessons/backpropagation-calculus) lessons,
- Stanford CS231n's [optimization notes](https://cs231n.github.io/optimization-1/),
- your three figures from `labs/week_02/output/` (as images) and your journal entry.

Prompts to run:

1. "Ask me to predict the behaviour of gradient descent on f(x) = a(x − c)² for different learning
   rates. Make me derive the stability limit myself before you confirm it."
2. "Walk me through the chain rule on a three-node computational graph with numbers, then give me a
   different graph to do myself."
3. "Explain why mini-batch SGD is used instead of full-batch gradient descent, using only my
   sources, in under 200 words."

## Stretch goals (optional)

1. **Momentum.** Add momentum to `gradient_descent`: keep a velocity `v = beta * v + grad` and step
   `x -= lr * v`, with `beta = 0.9`. Rerun the elongated bowl with $\eta = 0.01$. How many steps to
   reach $f < 10^{-6}$ now? Read Distill's [*Why Momentum Really Works*](https://distill.pub/2017/momentum/)
   to understand why.
2. **Rosenbrock's banana.** Minimize $f(x, y) = (1 - x)^2 + 100(y - x^2)^2$ from $(-1.5, 2)$. Derive
   the gradient, check it with `numerical_gradient`, then find the largest learning rate that
   doesn't diverge. This curved valley is a classic optimizer stress test.
3. **Learning-rate finder.** For the 1D bowl, sweep $\eta$ from $10^{-3}$ to 1.2 on a log grid and
   plot "loss after 20 steps" against $\eta$. This is the idea behind the learning-rate (LR) range test you'll use in
   Month 2.

## Further reading

- 3Blue1Brown, [*Essence of calculus*](https://www.3blue1brown.com/topics/calculus) (chapters 1–4)
  and the [*Neural networks*](https://www.3blue1brown.com/topics/neural-networks) series (chapters
  2–4: gradient descent and backpropagation).
- Deisenroth, Faisal and Ong, [*Mathematics for Machine Learning*](https://mml-book.github.io/),
  chapter 5 (vector calculus, including gradients and backpropagation) and section 7.1 (gradient
  descent). Free PDF.
- Stanford CS231n notes: [*Optimization*](https://cs231n.github.io/optimization-1/) and
  [*Backpropagation, intuitions*](https://cs231n.github.io/optimization-2/). Short, practical, with
  computational-graph pictures.
- Sebastian Ruder, [*An overview of gradient descent optimization algorithms*](https://arxiv.org/abs/1609.04747)
  (arXiv, 2016). Momentum, Adam and friends. Skim now, read properly on Day 24.
- Gabriel Goh, [*Why Momentum Really Works*](https://distill.pub/2017/momentum/) (Distill). Interactive
  plots of exactly the zigzag you saw today.

## New terms

training, loss function, optimization, derivative, slope, central difference, analytic derivative,
numerical derivative (finite differences), gradient checking, partial derivative, gradient,
gradient descent, learning rate, convergence, divergence, ill-conditioning, momentum, Adam,
hyperparameter, chain rule, computational graph, backpropagation, global minimum, local minimum,
saddle point, convex function, feature scaling, zigzag, stochastic gradient descent (SGD),
mini-batch, epoch, batch size, trajectory
