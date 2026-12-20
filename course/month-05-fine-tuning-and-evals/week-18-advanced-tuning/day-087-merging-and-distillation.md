# Day 87 — Merging adapters, model merging, knowledge distillation

> **Month 5 · Week 18 · Session 87 of 120** · ~2 hours
> **Prerequisites:** Day 83 (LoRA as $W + \frac{\alpha}{r}BA$); Day 84 (the `triage-v1` adapter); Day 86 (the `triage-dpo` adapter)
> **You will leave with:** merged models you've checked against the adapters, task-vector arithmetic with DARE, TIES and SLERP written from scratch, a merge that beats both of its parents, and a distilled classifier, plus a clear sense of when each technique helps

## Learning objectives

- **Merge** a LoRA adapter into its base model with `merge_and_unload`, and **verify** that outputs are unchanged.
- **Explain** task vectors, and **implement** linear (task arithmetic), SLERP (spherical linear interpolation), TIES and DARE merging.
- **Combine** two adapters with PEFT's `add_weighted_adapter`, and **show** it equals your own linear merge.
- **Implement** Hinton-style logit distillation, and **decide** when a student trained on a teacher's soft labels should beat one trained on gold labels.
- **Recognise** selection bias when you choose a merge recipe by its eval score.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 86 |
| 0:10–0:45 | Learn | Serving adapters vs merged models; task vectors; merge methods; distillation |
| 0:45–1:45 | Build | merge_and_unload → task-vector variants → two-adapter merges → distillation |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Why was the DPO loss exactly 0.693 at step 0 on Day 86?
2. DPO lowered eval accuracy from 0.765 to 0.725. What did the confusion matrix show?
3. From Day 83: a LoRA layer computes $h = Wx + \frac{\alpha}{r} BAx$. What single matrix could replace $W$ to give the same output?

<details>
<summary>Answers</summary>

1. The policy started as an exact copy of the reference, so every log-ratio was 0, and $-\log \sigma(0) = \log 2 \approx 0.693$.
2. DPO fixed many question and docs mistakes, but feature recall collapsed from 34 of 34 to 9 of 34. Most rejected answers in the pairs were `feature`, so the model learned "say feature less".
3. $W' = W + \frac{\alpha}{r} BA$. That's exactly what merging does.

</details>

## Learn (35 min)

### 1. Adapters or merged weights?

A LoRA adapter can be served in two ways:

| | Keep the adapter separate | Merge it into the base (`merge_and_unload`) |
| --- | --- | --- |
| Inference cost | an extra $BAx$ per targeted layer | none: it's a plain model again |
| Storage | about 10 MB per adapter, one shared base | a full copy of the model per variant |
| Switching | swap adapters per request; servers such as vLLM can serve many LoRAs on one base | one model per deployment |
| Quantized bases | fine | merging into a 4-bit base needs dequantising first, which loses QLoRA's memory savings |

Merge when you serve one variant at high volume. Keep adapters separate when you have many customers or tasks on one base.

> **In production:** merging into a quantized base is a common trap. The usual recipe is to load the base in bf16, merge the adapter, then quantize the merged model for serving (with GPTQ, AWQ or GGUF, which you'll meet on Days 102–103). Always compare a sample of outputs before and after, as today's lab does.

### 2. Task vectors

Ilharco et al. (2023) called the difference between fine-tuned and base weights a **task vector**: $\tau = W_{\text{ft}} - W_{\text{base}}$. For a LoRA fine-tune, $\tau = \frac{\alpha}{r} BA$ in every targeted layer and zero everywhere else. Task vectors support arithmetic:

- **Scaling**, $W_{\text{base}} + \lambda \tau$: turn a fine-tune up or down. $\lambda = 0$ is the base model and $\lambda = 1$ the fine-tune; $\lambda > 1$ extrapolates.
- **Addition**, $W_{\text{base}} + \tau_A + \tau_B$: try to get both skills, for example triage plus summarisation, from one model.
- **Negation**, $W_{\text{base}} - \tau$: remove a behaviour, for example a fine-tune that made a model toxic.

Addition works surprisingly often, because fine-tunes of the same base tend to move in nearly orthogonal directions. When they collide, the merge methods below try to reduce the interference.

### 3. Merge methods

| Method | What it does | When |
| --- | --- | --- |
| **Linear** (task arithmetic) | $\sum_i w_i \tau_i$ | the simple baseline; try it first |
| **SLERP** | interpolates along the arc between two weight vectors instead of the straight line, so the norm doesn't shrink when they point in different directions | exactly two models |
| **TIES** (Yadav et al. 2023) | **trim** each $\tau$ to its largest-magnitude entries, **elect** a sign per entry by total mass, then average only the entries that agree with it | several models whose updates conflict |
| **DARE** (Yu et al. 2024) | drop each entry of $\tau$ with probability $p$, and rescale survivors by $1/(1-p)$ so the expected value is unchanged | before TIES or linear merging; shows how redundant fine-tuning deltas are |

For two vectors $a$ and $b$ at angle $\theta$, SLERP is:

$$\text{slerp}(a, b, t) = \frac{\sin((1-t)\theta)}{\sin\theta}\,a + \frac{\sin(t\theta)}{\sin\theta}\,b$$

In words: weight the two endpoints so the result moves at constant speed along the arc between them.

**mergekit** (Arcee) is the standard tool for merging full models. A YAML file lists the models, the method (`linear`, `slerp`, `task_arithmetic`, `ties`, `dare_ties`, `dare_linear`, `della` and others) and per-layer weights. Many community models on the Hugging Face Hub are merges built with it. Note its licence: LGPL v3 (GNU Lesser General Public License) at the time of writing, and it has changed before, so check the current one against your organisation’s policy before you ship mergekit inside a product. For adapters, PEFT's `add_weighted_adapter` offers `linear`, `cat`, `svd`, `ties`, `dare_linear`, `dare_ties` and `magnitude_prune`, plus `_svd` variants. `linear`, `ties` and the DARE variants need adapters of equal rank. `cat` concatenates the A and B matrices, so the ranks add up, and it's an exact linear merge.

### 4. Knowledge distillation

**Knowledge distillation** (Hinton et al. 2015) trains a small **student** to match a larger **teacher's** output distribution, not just its top answer. The teacher's probabilities ("**soft labels**") carry more information than a one-hot label: "70% bug, 25% question" tells the student these issues look alike. Softening both distributions with a **temperature** $T > 1$ exposes more of that structure:

$$\mathcal{L} = \alpha \, T^2 \, \mathrm{KL}\big(\text{softmax}(z_t/T) \,\|\, \text{softmax}(z_s/T)\big) + (1-\alpha)\, \mathrm{CE}(z_s, y)$$

In words: a weighted mix of "match the teacher's softened probabilities" and ordinary cross-entropy on the gold labels. The $T^2$ factor keeps the gradient of the soft term on the same scale as the hard one.

Distillation for LLMs comes in three flavours:

- **Logit distillation**, as above. It needs the teacher's logits and a shared vocabulary.
- **Sequence-level distillation**: fine-tune on text the teacher *generates* (Day 82's synthetic data). Check the provider's terms first.
- **On-policy distillation**: the student generates, and the teacher scores the student's tokens (GKD). TRL 1.20 has a `DistillationTrainer` and an experimental `GKDTrainer`.

The catch: a student can't learn what the teacher doesn't know. Distillation helps when the teacher is better than the student could be on its own, and when you have lots of unlabelled inputs for the teacher to label.

## Build (60 min)

The reference solution is [`labs/week_18/day_087_merging_distillation.py`](../../../labs/week_18/day_087_merging_distillation.py). The merge and distillation functions are in [`labs/week_18/merging.py`](../../../labs/week_18/merging.py), tested in [`labs/week_18/test_preference_and_merging.py`](../../../labs/week_18/test_preference_and_merging.py).

```bash
uv run python labs/week_18/day_087_merging_distillation.py    # run day_086_dpo.py first
uv run pytest labs/week_18/test_preference_and_merging.py -k "slerp or trim or ties or dare or distillation"
```

This lab is over the usual 2-minute budget: about 15 minutes on the shared reference host, for nine evaluations on all 149 eval issues. The teacher's logits are cached in `labs/week_18/output/`.

### Step 1 — merge_and_unload (10 min)

```python
merged = copy.deepcopy(peft_model).merge_and_unload()
```

Compare the label logits of the adapter model and the merged model on 16 prompts, and time both:

```text
type after merge: LlamaForCausalLM
max |logit difference| adapter vs merged: 3.05e-05
16 prompts: adapter 14.4s, merged 10.8s
```

**What just happened?** The merged model is a plain `LlamaForCausalLM` with no PEFT wrapper, and its logits match the adapter's to within floating-point rounding (3 × 10⁻⁵). It's about 25% faster on CPU, because it skips the extra $BAx$ products in 210 layers. Use `deepcopy` first: `merge_and_unload` modifies the model in place, and you'll want the adapter version again in Step 3.

### Step 2 — Task-vector arithmetic (20 min)

Compute $\tau$ for every weight matrix the adapter changed, and write a helper that loads $W_{\text{base}} + \tau'$ into the model for any modified $\tau'$. In `merging.py`, write `trim`, `ties_merge` and `dare`; the tests check that DARE is unbiased and that TIES resolves sign conflicts.

```text
task vector: 210 weight matrices, 106.2M entries (the adapter itself has 2.44M)
  base (lambda=0)          accuracy=0.376  (54s)
  lambda=0.5               accuracy=0.550  (71s)
  lambda=1.0 (= merged)    accuracy=0.765  (46s)
  lambda=1.5               accuracy=0.799  (30s)
  DARE drop 90%            accuracy=0.792  (35s)
  TIES trim to top 20%     accuracy=0.691  (64s)
```

**What just happened?**

- **The task vector is low-rank but not small.** It touches 106M entries, but it's generated by 2.44M adapter parameters.
- **Scaling works smoothly.** $\lambda = 0$ and $\lambda = 1$ reproduce Day 84's base (0.376) and adapter (0.765) exactly. $\lambda = 1.5$ does *better*, 0.799, which hints that 30 steps undertrained the adapter. Turning it up is like training a little longer in the same direction.
- **DARE dropped 90% of the deltas and lost nothing.** It scored 0.792, slightly *higher*. That's the DARE paper's finding: fine-tuning deltas are highly redundant. One random drop isn't evidence of improvement, though; re-run with other seeds before you believe the extra 2.7 points.
- **TIES trimming to the top 20% hurt** (0.691). Magnitude trimming isn't random: for a low-rank update, the small entries still carry structure, and trimming them biases the result.

### Step 3 — Merge two fine-tunes (15 min)

You have two fine-tunes of the same base: SFT (`triage-v1`) and SFT+DPO (`triage-dpo`). First, check PEFT's adapter merging against your own:

```python
peft_model.load_adapter("labs/week_18/output/adapters/triage-dpo", adapter_name="dpo")
peft_model.add_weighted_adapter(["default", "dpo"], [0.5, 0.5], "half_half", combination_type="cat")
peft_model.set_adapter("half_half")
```

```text
peft add_weighted_adapter('cat') vs our linear merge: max |logit diff| = 3.81e-05
  SLERP(SFT, SFT+DPO, t=0.0) accuracy=0.765
  SLERP(SFT, SFT+DPO, t=0.5) accuracy=0.859
  SLERP(SFT, SFT+DPO, t=1.0) accuracy=0.725
```

**What just happened?** PEFT's `cat` merge of two rank-8 adapters is a rank-16 adapter, and it equals `linear_merge([τ_sft, τ_dpo], [0.5, 0.5])` to within rounding. Then the surprise: the SLERP halfway point scores **0.859**, well above both parents (0.765 and 0.725). Day 86 showed that DPO moved in a useful direction (it fixed questions and docs) but overshot (it broke feature). Halfway gets most of the fix with less of the damage. Merging two models that each made *different* mistakes is the same idea as "model soups" (Wortsman et al. 2022).

Now be sceptical. You tried three values of $t$ and picked the best on the eval split, so 0.859 is an optimistic estimate: **selection bias**. With 149 issues, one accuracy number has a 95% confidence interval of roughly ±6 points. Day 90 settles it on the untouched test split.

### Step 4 — Distil the LLM into a TF-IDF student (15 min)

The teacher is the merged SFT model. It labels 160 training issues it never saw; its logits are the soft labels. The student is a linear layer over TF-IDF (term frequency–inverse document frequency) features, trained for 300 steps with `distillation_loss` at $T = 2$ and three values of $\alpha$:

```text
teacher on eval: 0.765
  student, gold labels only (alpha=0)  accuracy=0.953  macro-F1=0.943  agrees with teacher=0.738
  student, mix (alpha=0.5)             accuracy=0.859  macro-F1=0.836  agrees with teacher=0.799
  student, teacher only (alpha=1)      accuracy=0.725  macro-F1=0.676  agrees with teacher=0.779
```

**What just happened?** Distillation worked *as designed* and still lost. The student trained only on the teacher's soft labels learned to imitate the teacher. It agrees with it on 78% of eval issues and inherits its mistakes, finishing slightly below the teacher at 0.725. The same student trained on 160 gold labels scores 0.953, because for this task a bag of words is simply a better model than a 135M-parameter LLM fine-tuned for 30 steps. **Distil from a teacher that's better than your student could be on its own.** In practice that means a large LLM, or an ensemble, labelling plenty of unlabelled data for a small, fast model. Here, the gold labels win.

> **In production:** the most common real use of distillation is "LLM labels data, small model serves". A frontier model labels 50,000 tickets once, a classifier or small LLM learns from those labels, and the expensive model is used only for the uncertain cases. Check the teacher's terms of use for training other models (Day 82). Then measure the student against gold labels, never only against the teacher.

## Reflect (15 min)

### Check your understanding

1. When would you keep LoRA adapters separate in production instead of merging them?
2. What is a task vector for a LoRA fine-tune, and why does its rank stay low?
3. Why does DARE rescale the surviving entries by $1/(1-p)$?
4. The SLERP merge scored 0.859 on eval. Why might it score lower on test, and how would you find out?
5. In Step 4, why did the teacher-only student score below the gold-label student?

<details>
<summary>Answers</summary>

1. When many tasks or customers share one base model: serving systems can hot-swap or batch many adapters on one base, and each adapter costs megabytes instead of a full model. Also when the base is quantized, because merging into 4-bit weights needs dequantising.
2. It's $W_{\text{ft}} - W_{\text{base}} = \frac{\alpha}{r} BA$ in each targeted layer. $B$ has $r$ columns and $A$ has $r$ rows, so their product has rank at most $r$ (8 here), however many entries it touches.
3. So that the expected value of each entry is unchanged: $(1-p) \cdot \frac{\tau}{1-p} = \tau$. Without rescaling, dropping 90% would shrink the task vector to a tenth of its size, like setting $\lambda = 0.1$.
4. Because you chose $t = 0.5$ out of three options *by* its eval score, which selects for luck as well as skill. With 149 issues, the interval is about ±6 points. Measure once on the untouched test split, with a confidence interval (Day 90).
5. Distillation teaches the student to imitate the teacher, mistakes included, so the teacher's accuracy (0.765) caps the student. The gold labels carry the truth directly, and TF-IDF is a strong model for this task.

</details>

### Journal prompt

List the fine-tuned or customised models your team runs today, or plans to. For each, would you serve it as an adapter or merge it? Is there a pair of models whose merge you'd want to try, and what eval would convince you to ship the merge?

### Study with NotebookLM

Add to your **Week 18** notebook: this session file; the [TIES-Merging paper](https://arxiv.org/abs/2306.01708); the [DARE paper](https://arxiv.org/abs/2311.03099); the [PEFT model-merging guide](https://huggingface.co/docs/peft/en/developer_guides/model_merging); the [mergekit README](https://github.com/arcee-ai/mergekit).

Prompts:

- "Compare linear, SLERP, TIES and DARE merging in a table: inputs, steps, failure modes."
- "Explain why fine-tuning deltas are so redundant that DARE can drop 90% of them."
- "Quiz me on when knowledge distillation helps and when it can't."

## Stretch goals (optional)

1. **Seeds matter.** Repeat the DARE 90% run with five generator seeds. What's the spread of accuracies, and is 0.792 above the adapter's 0.765 for most seeds?
2. **Sweep t.** Evaluate SLERP at $t \in \{0.25, 0.375, 0.5, 0.625, 0.75\}$ on a *different* 74-issue half of eval than the one you use to report. Does the best $t$ hold up on the other half?
3. **A mergekit config.** Write a mergekit YAML that would SLERP the two *merged* models (save them with `save_pretrained`). Run it if you're happy to install mergekit in a separate environment, and compare with Step 3.

## Further reading

- Hinton, Vinyals and Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) (2015).
- Ilharco et al., [Editing Models with Task Arithmetic](https://arxiv.org/abs/2212.04089) (2023).
- Yadav et al., [TIES-Merging: Resolving Interference When Merging Models](https://arxiv.org/abs/2306.01708) (2023).
- Yu et al., [Language Models are Super Mario: Absorbing Abilities from Homologous Models as a Free Lunch](https://arxiv.org/abs/2311.03099) (2024): DARE.
- Wortsman et al., [Model soups](https://arxiv.org/abs/2203.05482) (2022).
- Hugging Face PEFT, [Model merging guide](https://huggingface.co/docs/peft/en/developer_guides/model_merging); [mergekit](https://github.com/arcee-ai/mergekit).

## New terms

merge_and_unload, task vector, task arithmetic, SLERP (spherical linear interpolation), TIES-Merging, DARE (Drop And REscale), mergekit, add_weighted_adapter, model soup, selection bias, knowledge distillation, teacher / student, soft labels, distillation temperature, on-policy distillation (GKD)
