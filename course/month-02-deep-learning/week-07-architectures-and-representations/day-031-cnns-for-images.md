# Day 31 — Convolutional neural networks (CNNs) for images

> **Month 2 · Week 7 · Session 31 of 120** · ~2 hours
> **Prerequisites:** Day 23 (`nn.Module`), Day 24 (the training loop), Day 27 (augmentation), Day 28 (compute vs memory)
> **You will leave with:** the ability to calculate a convolutional layer's output shape, parameter count and receptive field by hand; a measured comparison of a CNN against an equally sized MLP on images; and an understanding of what "weight sharing" buys you and what it does *not* buy you

## Learning objectives

- **Explain** convolution as a small learned filter slid across the image, and say what **weight sharing** and **locality** mean.
- **Compute** the output size of convolution and pooling layers, count their parameters, and find a unit's receptive field.
- **Compare** a CNN with a parameter-matched MLP and explain why equal parameters do not mean equal compute.
- **Measure** a network's sensitivity to translation, and use data augmentation to teach invariance that the architecture does not provide.
- **Inspect** learned filters and feature maps.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 30 |
| 0:10–0:45 | Learn | Convolution, shape arithmetic, pooling, receptive fields, inductive bias |
| 0:45–1:45 | Build | Shape arithmetic; train a CNN and an MLP; shift test; augmentation; plots |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Name the concerns that Day 30 separated in a training project.
2. Why does `TrainConfig.load` reject unknown keys?
3. What does `deterministic=True` promise, and what can still differ between two machines?
4. Why can't one run per configuration tell you which of two learning rates is better?

<details>
<summary>Answers</summary>

1. Data, model, the training loop (trainer) and configuration.
2. A misspelt key would silently fall back to a default and run the wrong experiment.
3. The same results on the same environment. Hardware, library versions and floating-point operation order can still change the numbers slightly.
4. The seed-to-seed spread (about ±0.01 AUC on the CI data) can be as large as the difference you are trying to measure.

</details>

## Learn (35 min)

### 1. Why an MLP is a poor fit for images

A 28×28 grey-scale image has 784 numbers. A fully connected layer with 128 units connects every pixel to every unit: 784 × 128 ≈ 100,000 weights, and it learns each of them independently. That has two consequences:

- **No sense of neighbourhood.** The network is given the pixels as a flat list. If you shuffled the pixel positions with the same fixed permutation for every image, an MLP would train exactly as well. It has no idea that pixel (5, 5) sits next to pixel (5, 6), so it must *learn* what spatial structure means.
- **No reuse.** A vertical edge in the top-left corner and a vertical edge in the bottom-right corner are, to the MLP, unrelated patterns, each learned from scratch from the examples that happen to contain it.

A **convolutional neural network (CNN)** builds two assumptions into the architecture. These assumptions are called an **inductive bias**: a restriction on which functions the model can represent, chosen because it matches the data.

1. **Locality.** Useful features (edges, corners, textures) are made from *nearby* pixels.
2. **Translation equivariance via weight sharing.** The same feature detector is useful *everywhere* in the image, so use the same weights at every position.

> **Infra analogy.** A convolution is a `map` over positions: one small function, applied at every location, with the same parameters. An MLP is a lookup table with a separate entry for each input position. The `map` version needs a tiny fraction of the parameters, but it can only express functions that are "the same everywhere". That's the trade: fewer parameters in exchange for an assumption. Where the analogy breaks: a CNN stacks many such maps, each reading the output of the last, so the combined function can still be position-dependent in the end.

### 2. What a convolution layer does

A **convolutional layer** has a set of **filters** (also called **kernels**). Each filter is a small grid of weights, say 3×3. To produce its output, the filter is placed at every position of the input, multiplied element by element with the patch under it, summed, and a bias is added. The grid of results is a **feature map**: it shows where in the image the filter's pattern was found.

For a layer with `C_in` input **channels** (grey-scale has 1, RGB has 3), `C_out` filters and a `k × k` kernel:

- Each filter has `C_in × k × k` weights (it reads *all* input channels) plus one bias.
- The layer has `C_out × (C_in × k × k + 1)` parameters, **regardless of the image size**. That is the point of weight sharing.
- Our first layer: `Conv2d(1, 16, kernel_size=3)` has 16 × (1 × 3 × 3 + 1) = 160 parameters. A 3×3 filter is 9 weights, reused at all 784 positions.

Four knobs change the output size:

| Knob | Meaning | Effect |
| --- | --- | --- |
| **kernel size** `k` | How wide a patch each filter sees | Larger sees more, costs more |
| **stride** `s` | How far the filter jumps between positions | `s = 2` halves the output |
| **padding** `p` | Zeros added around the border | `p = (k-1)/2` keeps the size ("same" padding) |
| **dilation** `d` | Gaps inside the kernel | Rarely needed today |

The output size along one dimension is

```text
out = floor((n + 2p − d·(k − 1) − 1) / s) + 1
```

**Pooling** layers reduce the resolution. **Max pooling** with a 2×2 window and stride 2 keeps the largest value in each 2×2 block, halving height and width. It has no parameters, and it gives a bit of robustness to tiny shifts: the exact position within a block no longer matters.

A typical **CNN** alternates *convolution → non-linearity (ReLU) → pooling* a few times (building a **feature hierarchy**: edges, then textures and parts, then objects), then flattens the final feature maps and finishes with ordinary fully connected layers that produce class scores.

### 3. The receptive field

The **receptive field** of a unit is the region of the *input image* that can influence it. One 3×3 convolution gives each unit a 3×3 view. Stacking layers widens the view: a second 3×3 convolution on top sees 5×5 of the original. Pooling and stride make the view grow faster, because one step in a deeper layer corresponds to several pixels of the input. For `(kernel, stride)` layers, the recurrence is: `rf += (k − 1) × jump`, then `jump *= stride`, starting from `rf = 1, jump = 1`. The lab implements it in `receptive_field`.

Why it matters: a classifier can't use information outside a unit's receptive field. If you need the network to recognise a large object, a deep enough stack (or a large enough stride) must make the receptive field at the end at least as big as the object.

### 4. Equivariance is not invariance

**Equivariant** means *if the input shifts, the feature map shifts with it*. A convolution is equivariant to translation by construction. **Invariant** means *the final answer does not change*. A classifier needs invariance ("a shoe is a shoe wherever it is"), and a CNN only gets part of the way: convolutions are equivariant, pooling adds a little local invariance, and the fully connected head at the end sees **where** each feature is, since flattening ties each position to its own weights.

That's the hypothesis we will test today: the CNN should be more robust to shifts than the MLP, but not immune, and data augmentation should be able to close the gap.

### 5. Parameters are not compute

Count the multiply-accumulate operations (**MACs**) for one image:

- `conv1`: 28 × 28 positions × 16 filters × 9 weights = 112,896
- `conv2`: 14 × 14 × 32 × (16 × 9) = 903,168
- `fc1` + `fc2`: 100,352 + 640 = 100,992

About **1.1 million MACs**, against about **109 thousand** for an MLP of the same size. The CNN has roughly the same number of parameters yet needs about ten times the computation, because each weight is *reused* at many positions. Weight sharing saves **memory**; it *costs* **compute**. The Day 28 distinction between the memory (VRAM) bill and the compute bill applies directly. Notice also where the CNN's parameters are: 100,416 of its 105,866 (95%) are in the first fully connected layer, not in the convolutions. Convolutions are parameter-efficient; the flatten-and-classify head is not.

> **In production.** Image models are usually the *compute*-heavy kind, and they run at inference on a lot of requests. Measure latency on the target hardware before choosing an architecture: FLOPs (floating-point operations) and parameter counts are proxies, and they disagree.

## Build (60 min)

All code is in [`labs/week_07/vision.py`](../../../labs/week_07/vision.py) and [`day_031_cnn.py`](../../../labs/week_07/day_031_cnn.py).

```bash
uv run python labs/week_07/day_031_cnn.py
```

The first run downloads FashionMNIST (about 30 MB; 70,000 28×28 images of ten clothing classes) to `~/.cache/ml-engineering-workshop/torchvision`. The script uses a random 12,000-image training subset and 2,000 test images so that the whole thing runs in about a minute on a laptop CPU (54 seconds in the reference run, including the download).

### Step 1 — Do the arithmetic first (10 min)

```text
after conv1 3x3 pad 1 : 28x28
after pool 2x2        : 14x14
after conv2 3x3 pad 1 : 14x14
after pool 2x2        : 7x7
receptive field of one unit after conv2 + pool: 10 pixels

parameters: CNN 105,866  |  MLP 109,386
conv1 weights: (16, 1, 3, 3) -> 16 filters, each 1x3x3 = 9 weights shared across all 28x28 positions
```

**What just happened?** We computed every intermediate shape before training anything. That habit, writing the shape on paper first, prevents most of the "mat1 and mat2 shapes cannot be multiplied" errors you'll meet. Padding of 1 kept the size at 28 and 14; pooling halved it. After the second pooling the network has 32 channels of 7×7, which is the 32 × 7 × 7 = 1,568 inputs of `fc1`. Each final unit sees a 10×10 pixel window of the original image (the full image is 28×28, so the deepest convolutional units each see about an eighth of its area).

The two networks are matched on parameters on purpose, 105,866 against 109,386, so that any difference is about *structure*, not capacity.

### Step 2 — Train both (10 min)

```text
train (12000, 1, 28, 28), test (2000, 1, 28, 28)
MLP: test accuracy by epoch 0.795 -> 0.825 -> 0.840 -> 0.842   (1s)
CNN: test accuracy by epoch 0.779 -> 0.850 -> 0.848 -> 0.862   (14s)
```

Four epochs of AdamW with a one-cycle learning-rate schedule (Day 26), same seed, same batches.

**What just happened?** The CNN ended about two points ahead (86.2% against 84.2%), and it did so for the same number of parameters, at **14 times the wall-clock time**. Be careful with how strongly you read this:

- **It is one seed on 2,000 test images.** A 95% interval on an accuracy of 0.86 with n = 2,000 is about ±0.015, so the gap is suggestive, not proven. A proper comparison would use several seeds, as you did on Day 24.
- **The per-epoch test accuracy is displayed, not used.** Nothing in the lab selects a model or stops training based on it, so there is no selection effect here. If you *did* use it to choose an epoch, it would no longer be a test set (Day 11).
- **The gap grows with image size and difficulty.** On a 28×28 grey-scale set, a plain MLP does well. The CNN advantage is typically much larger on larger, more cluttered images, where the MLP's lack of structure hurts.

The timing is the more important lesson: for an infra engineer, *the CNN's parameter count tells you its storage cost; its MAC count tells you its time cost*, and here they differ by an order of magnitude.

### Step 3 — Does the network understand "where"? (15 min)

The script shifts every test image right by `k` pixels, filling the gap with background, and re-measures accuracy:

```text
test accuracy when every test image is shifted right by k pixels:
  k     MLP     CNN
  0   0.842   0.862
  1   0.769   0.825
  2   0.558   0.763
  3   0.364   0.524
  4   0.271   0.329
```

**What just happened?** Both models are hurt, but the MLP collapses faster: at a two-pixel shift it loses 28 points against the CNN's 10. That's the inductive bias showing: because the CNN's filters are shared and its pooling absorbs small movements, nearby positions look similar to it. By k = 4 the CNN is also poor, though (0.329). A shift of four pixels is a seventh of the image. The CNN is *more* translation-robust than the MLP, not translation-*invariant*. The reason is the head: after flattening, `fc1` has a separate weight for each of the 7 × 7 positions, so it learned *where* things usually are in the training images.

**Try it.** Shift in the vertical direction (`shift_images(x, 0, k)`) and with negative `k`. Do you see the same pattern?

### Step 4 — Teach the invariance the architecture lacks (10 min)

If the model must be robust to shifts, *show it shifted examples*. This is the augmentation idea from Day 27 applied to a concrete nuisance factor: each training batch is randomly translated by up to ±3 pixels in each direction.

```text
CNN trained with random shifts of up to 3 px (17s):
  shift 0: plain CNN 0.862  augmented CNN 0.817
  shift 2: plain CNN 0.763  augmented CNN 0.807
  shift 4: plain CNN 0.329  augmented CNN 0.732
```

**What just happened?** Augmentation cost about 4.5 points at shift 0 (0.862 → 0.817), and bought back 4 points at shift 2 and 40 points at shift 4. This is the trade-off in miniature: **robustness is bought with training distribution, and it's paid for in in-distribution accuracy** when the model's capacity or training budget is fixed (here, four epochs). The augmented model sees harder, more varied data, so in four epochs it fits the unshifted images slightly less well. With a longer schedule the gap at shift 0 would probably shrink; we didn't test that, so treat it as a hypothesis (it's the first stretch goal).

The engineering question is never "should I augment?" in the abstract. It's: **what variation will production data contain?** If your camera is fixed and products are always centred, shift augmentation costs accuracy for nothing. If users take the photos, you want it.

### Step 5 — Look at what it learned (10 min)

The script saves two plots in `labs/week_07/output/`:

- `day_031_filters.png`: the 16 learned 3×3 filters of `conv1`. Expect a mixture of oriented edge-like and blob-like patterns. They're noisy after four epochs; this is normal.
- `day_031_feature_maps.png`: the same test image after `conv1` + ReLU, one map per filter. Different filters light up on different parts of the garment: edges, the interior of the shape, the background.

Open them. Interpretability here is limited: we can see what the *first* layer does, but deeper layers get much harder to read. The deeper you go, the more useful the *behavioural* tool is (what errors does it make? Day 35) compared with the visual one.

### Experiments to try (optional)

1. Remove the max-pooling in `features` and keep the rest. What happens to the number of parameters in `fc1`, to training time and to shift robustness?
2. Replace the second convolution by one with `stride=2`. Compare the shapes.
3. Add `nn.BatchNorm2d` after each convolution (Day 26). Does the CNN train faster in the first epoch?

## Reflect (15 min)

### Check your understanding

1. `Conv2d(3, 64, kernel_size=5)` on a 32×32 RGB image with `padding=2`: what is the output shape and how many parameters does the layer have?
2. Why does a convolutional layer have the same number of parameters whether the image is 28×28 or 2,800×2,800?
3. Two networks have the same number of parameters. Why might one train 14 times slower?
4. What is the difference between equivariance and invariance, and which one does a convolution have?
5. In Step 3 the CNN lost less accuracy than the MLP under shifts, but still collapsed at k = 4. Name the layer mostly responsible, and say why.
6. Your product photos are always centred and cropped. A colleague suggests ±3 px shift augmentation. What would you tell them?

<details>
<summary>Answers</summary>

1. Output 64 × 32 × 32 (padding 2 keeps 32 with a 5×5 kernel). Parameters: 64 × (3 × 5 × 5 + 1) = 4,864.
2. The filters are the same size and are shared across positions, so the weight count depends only on kernel size and channels, not on the spatial size. (The *compute* and the *activation memory* do grow with image size.)
3. Parameters count memory; compute depends on how often each weight is *used*. The CNN reuses each filter weight at hundreds of positions, so it does about 10× the multiply-accumulates for similar parameters.
4. Equivariant: shift the input, the output map shifts the same way. Invariant: the output doesn't change. A convolution is equivariant; classification needs invariance, which pooling and augmentation add partially.
5. `fc1`, after the flatten: it has separate weights for every spatial position, so it encodes where features usually appear.
6. If production data will also be centred, augmentation costs some in-distribution accuracy for no benefit (we measured about 4.5 points on a short schedule). Check what variation production data actually contains, and test it before adding the augmentation.

</details>

### Journal prompt

In `ml-lab/journal/day-031.md`: *"Write down the two inductive biases of a CNN. For your own work (CI logs? build graphs? telemetry time series? configuration files?), name one data type that has locality and shared-structure like an image, and one that doesn't. What would you use instead of an MLP for each?"*

### Study with NotebookLM

Add to your Week 7 notebook: this session, the Stanford CS231n [convolutional networks notes](https://cs231n.github.io/convolutional-networks/) and the PyTorch [`nn.Conv2d` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html).

Prompts to run:

1. "Derive the output-size formula for a convolution step by step, then work three examples with stride and dilation."
2. "Explain equivariance vs invariance for CNNs with a concrete shifted-image example, and quiz me with five questions."
3. "What inductive biases do MLPs, CNNs and RNNs have? Present as a table with the data type each suits."

## Stretch goals (optional)

- Train for 15 epochs and see whether the augmented CNN's gap at shift 0 closes.
- Implement the convolution by hand with `torch.nn.functional.unfold` and a matrix multiplication, and check that it matches `nn.Conv2d` with `torch.allclose`. This is how convolutions are often computed.
- Flip or rotate test images instead of shifting them. Which of the two does the model tolerate? Why does a *horizontal flip* make sense as augmentation for clothing but not for digits?
- Add a [global average pooling](https://docs.pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html) head instead of flatten + `fc1`. Compare the parameter count and the shift robustness.

## Further reading

- Stanford CS231n, [Convolutional Neural Networks for Visual Recognition](https://cs231n.github.io/convolutional-networks/): a clear treatment of shapes and parameter counts.
- Dumoulin and Visin, [A guide to convolution arithmetic for deep learning](https://arxiv.org/abs/1603.07285): every shape formula, with animations.
- Zhang, Lipton, Li and Smola, [Dive into Deep Learning, chapter on convolutional neural networks](https://d2l.ai/chapter_convolutional-neural-networks/index.html).
- Araujo, Norris and Sim, [Computing receptive fields of convolutional neural networks](https://distill.pub/2019/computing-receptive-fields/).
- Next: [Day 32](day-032-sequence-models-and-why-attention.md) turns to sequences.

## New terms

**convolution**, **filter / kernel**, **feature map**, **channel**, **stride**, **padding**, **dilation**, **max pooling**, **receptive field**, **weight sharing**, **locality**, **inductive bias**, **translation equivariance**, **invariance**, **feature hierarchy**, **multiply-accumulate (MAC)**
