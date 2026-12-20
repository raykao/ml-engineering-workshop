# Day 86 — Preference optimization: RLHF overview, DPO hands-on

> **Month 5 · Week 18 · Session 86 of 120** · ~2 hours
> **Prerequisites:** Day 84 (the `triage-v1` SFT adapter and its eval numbers); Day 85 (tracking fine-tunes); Month 2 (cross-entropy, sigmoid, log-probabilities)
> **You will leave with:** the Bradley–Terry and DPO losses written from scratch and checked against TRL to four decimal places, a preference dataset mined from your own model's mistakes, a DPO-tuned adapter, and a clear-eyed explanation of why it scored *worse*

## Learning objectives

- **Explain** the RLHF (reinforcement learning from human feedback) pipeline: SFT (supervised fine-tuning), a reward model, then PPO (Proximal Policy Optimization) with a KL (Kullback–Leibler) penalty.
- **Derive** the DPO (Direct Preference Optimization) loss from the Bradley–Terry model, and **implement** it in a few lines of PyTorch.
- **Build** a preference dataset (`prompt`, `chosen`, `rejected`) by mining hard negatives from an SFT model.
- **Train** an adapter with TRL's `DPOTrainer` on CPU, and **read** its reward metrics.
- **Diagnose** a preference-tuning run that improves its training metric but hurts the task metric.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Week 17 |
| 0:10–0:45 | Learn | Why preferences; RLHF with PPO; DPO; the preference-tuning family; preference data |
| 0:45–1:45 | Build | Losses from scratch → mine pairs → check against TRL → train → evaluate and diagnose |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. What does "assistant-only loss" mean in SFT, and why does it matter for a one-word answer like `bug`?
2. On Day 84, which beat the fine-tuned SmolLM2 adapter on the eval split, and by how much?
3. On Day 85, which three things did you log to MLflow so someone else could reproduce a fine-tune?

<details>
<summary>Answers</summary>

1. The loss is computed only on the tokens the assistant produces, not on the system prompt or the issue text. With a one-word answer, those few tokens are the whole training signal; without masking, the model would spend most of its capacity learning to reproduce issue text.
2. TF-IDF plus logistic regression: 0.953 accuracy against the adapter's 0.765 (macro-F1 0.736), so about 19 points.
3. Any three of: the full training config (hyperparameters and LoRA settings), fingerprints of the training and eval data, the base-model name and revision, the stepped loss curve, the before and after eval metrics, and the adapter files.

</details>

## Learn (35 min)

### 1. Why preferences, after SFT?

SFT teaches a model to imitate: "for this prompt, produce this answer". That's ideal when you can write the right answer down, as with a triage label. For many tasks you can't write the ideal answer, but you can easily say which of two answers is *better*: more helpful, safer, more concise, better formatted. **Preference data** captures that judgement as triples:

```json
{"prompt": "...", "chosen": "the better answer", "rejected": "the worse answer"}
```

Preference tuning also gives the model something SFT never does: **negative examples**. SFT only raises the probability of good answers. Preference tuning can also lower the probability of a specific bad answer that the model likes to give.

### 2. RLHF: reward model, then PPO

The recipe that made ChatGPT-style assistants work is described in the InstructGPT paper (Ouyang et al. 2022). It has three stages:

1. **SFT** on demonstrations written by people.
2. **Reward model.** Show people two model answers and ask which is better. Train a model $r(x, y)$ that scores an answer $y$ to a prompt $x$, using the **Bradley–Terry** model of pairwise comparisons:

   $$P(y_c \succ y_r \mid x) = \sigma\big(r(x, y_c) - r(x, y_r)\big), \qquad \mathcal{L}_{\text{RM}} = -\log \sigma\big(r(x, y_c) - r(x, y_r)\big)$$

   In words: the probability that people prefer the chosen answer $y_c$ over the rejected answer $y_r$ is the sigmoid of the difference in their rewards. The loss pushes that difference up.
3. **Reinforcement learning.** Generate answers with the policy (the model being trained), score them with the reward model, and update the policy with PPO to get higher rewards. A **KL penalty** keeps the policy close to a frozen **reference model** (the SFT model):

   $$\max_\pi \; \mathbb{E}\big[r(x, y)\big] - \beta \, \mathrm{KL}\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)$$

   Without that penalty, the policy finds strange outputs the reward model happens to love. This is **reward hacking**, and $\beta$ controls how far the policy may drift to chase reward.

PPO-based RLHF works, but it's heavy. It keeps four models in memory: the policy, the reference, the reward model and a value model. It also generates text inside the training loop and is notoriously sensitive to hyperparameters.

### 3. DPO: the same objective without a reward model

Rafailov et al. (2023) noticed that the KL-regularised objective above has a closed-form optimal policy:

$$\pi^*(y \mid x) \propto \pi_{\text{ref}}(y \mid x)\, \exp\!\big(r(x, y)/\beta\big)$$

Rearrange it, and the reward is just a log-probability ratio (plus a term that depends only on $x$):

$$r(x, y) = \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \text{const}(x)$$

Substitute that into Bradley–Terry. The constant cancels because both answers share the same prompt, and you get the **DPO loss**:

$$\mathcal{L}_{\text{DPO}} = -\log \sigma\!\Big(\beta \Big[\big(\log \pi(y_c \mid x) - \log \pi_{\text{ref}}(y_c \mid x)\big) - \big(\log \pi(y_r \mid x) - \log \pi_{\text{ref}}(y_r \mid x)\big)\Big]\Big)$$

In words: raise the chosen answer's probability *relative to the reference* by more than you raise the rejected answer's. Each bracketed term is an **implicit reward**. There's no reward model, no sampling and no value network: it's a classification-style loss over pairs, so it trains like SFT. The policy itself acts as the reward model, which is why the paper is subtitled "Your Language Model is Secretly a Reward Model".

Three things to remember:

- At step 0 the policy equals the reference, both implicit rewards are 0, and the loss is $-\log \sigma(0) = \log 2 \approx 0.693$. If your first logged loss isn't 0.693, something is wrong.
- $\log \pi(y \mid x)$ is the **sum** of the log-probabilities of the completion's tokens, never the prompt's tokens.
- $\beta$ (default 0.1) plays the same role as in RLHF. A smaller $\beta$ lets the policy drift further from the reference.

> **In production:** DPO-style training is how many open models are aligned after SFT, because it fits in the same training stack. When the reward is something you can *check*, such as a passing unit test or a correct maths answer, teams increasingly use online RL instead. GRPO (Group Relative Policy Optimization, from the DeepSeekMath paper) samples several answers per prompt and rewards the ones a program verifies; this is often called RLVR (reinforcement learning with verifiable rewards).

### 4. The preference-tuning family in TRL 1.x

TRL 1.20 has stable trainers for `SFTTrainer`, `RewardTrainer`, `DPOTrainer`, `KTOTrainer`, `GRPOTrainer` and `RLOOTrainer`. More are under `trl.experimental`, including ORPO, CPO, online DPO and GKD. Worth knowing:

| Method | Data it needs | Idea |
| --- | --- | --- |
| DPO | pairs | the loss above |
| IPO | pairs | a squared loss that resists overfitting to deterministic preferences (`loss_type=["ipo"]`) |
| KTO | single answers marked good or bad | no pairs needed; uses prospect theory |
| ORPO | pairs, no reference model | adds an odds-ratio penalty to the SFT loss, in one stage |
| GRPO / RLOO | prompts plus a reward function | online RL with sampling; no value model |

`DPOConfig(loss_type=[...], loss_weights=[...])` combines losses. For example, `loss_type=["sigmoid", "sft"]` adds an SFT term on the chosen answers, which helps stop the chosen answers' probability falling. That's a known DPO failure mode.

### 5. Where preference pairs come from

- **Human comparisons**, the original RLHF source. They're expensive and noisy: annotators agree with each other only about 63–81% of the time in the InstructGPT and MT-Bench studies.
- **AI feedback (RLAIF)**: a strong model judges pairs, sometimes against a written constitution (Anthropic's Constitutional AI). It's cheap, but it inherits the judge's biases (Day 93), and the provider's terms of use may restrict training on its outputs (Day 82).
- **On-policy mining.** Sample from *your* model and label its outputs. When the task has ground truth, as triage does, pair the right answer with the model's own favourite wrong answer. These **hard negatives** are where the model is most confidently wrong, so they carry the most signal. That's what today's lab does.

The pairs don't need to be perfect, but their *distribution* matters a great deal. You'll see why in Step 5.

## Build (60 min)

The reference solution is [`labs/week_18/day_086_dpo.py`](../../../labs/week_18/day_086_dpo.py). The losses and pair mining are in [`labs/week_18/preference.py`](../../../labs/week_18/preference.py), tested in [`labs/week_18/test_preference_and_merging.py`](../../../labs/week_18/test_preference_and_merging.py).

```bash
uv run python labs/week_18/day_086_dpo.py
uv run pytest labs/week_18/test_preference_and_merging.py -k "dpo or mine"
```

This lab is over the usual 2-minute budget: about 18 minutes on the shared reference host, of which DPO training took 10.5 minutes. An idle laptop is several times faster. The DPO adapter is saved to `labs/week_18/output/adapters/triage-dpo` for Day 87.

### Step 1 — The two losses from scratch (10 min)

In `preference.py`, write `bradley_terry_loss(r_chosen, r_rejected)` and `dpo_loss(policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta)`. The DPO function returns the mean loss and both implicit rewards. Then try some toy numbers:

```text
Bradley-Terry loss on toy rewards: 0.9823
DPO loss when policy == reference: 0.6931  (log 2 = 0.6931)
  chosen + 1.0 nats, rejected - 1.0: loss=0.5981  reward margin=0.20
  chosen + 5.0 nats, rejected - 5.0: loss=0.3133  reward margin=1.00
  chosen +20.0 nats, rejected -20.0: loss=0.0181  reward margin=4.00
```

**What just happened?** With $\beta = 0.1$, moving the log-probabilities apart by 2 nats in total buys a reward margin of only 0.2, and the loss barely moves. To get the loss near zero, the policy must move the two answers apart by 40 nats. That's a long way from the reference, and the KL interpretation is that $\beta$ makes such large moves expensive.

### Step 2 — Mine preference pairs from your SFT model (15 min)

The `triage-v1` adapter trained on 320 of the 723 clean training issues. Score 160 of the other 403 with `predict_rank`, then write `mine_pairs(rows, probs)`: chosen is the gold label; rejected is the highest-scoring *wrong* label. Keep every pair the model got wrong, then fill up to 96 with the correct pairs that had the smallest margin (the near-misses).

```text
SFT accuracy on 160 unseen training issues: 0.775  (253s)
pairs: 160  where SFT was wrong: 36  with a noisy gold label: 6
rejected label when SFT was wrong: {'feature': 23, 'bug': 10, 'docs': 2, 'question': 1}
training pairs: 96  (noisy gold labels among them: 6)
example pair: {"chosen": [{"role": "assistant", "content": "docs"}], "rejected": [{"role": "assistant", "content": "feature"}]}
```

**What just happened?** The pairs use TRL's conversational format: `prompt` is a list of messages and `chosen`/`rejected` are one-message lists, so TRL applies the chat template itself. Look closely at the rejected labels: in 23 of the 36 mistakes, the model's wrong answer was `feature`. Keep that in mind. Also, 6 of the pairs have a wrong gold label (Day 81's deliberate noise), so for those, DPO is being taught to prefer the wrong answer.

### Step 3 — Check your maths against TRL before training (10 min)

Write `sequence_logps(model, tok, prompt, completion)`. It renders prompt and prompt+completion with the chat template, checks that the prompt tokens are a prefix, and sums the log-probabilities of the completion tokens only. Then build the trainer:

```python
args = DPOConfig(
    output_dir="labs/week_18/output/dpo-trainer",
    beta=0.1,
    learning_rate=5e-5,              # TRL's default is 1e-6 (for full fine-tuning); LoRA needs more
    lr_scheduler_type="constant",
    max_steps=12,
    per_device_train_batch_size=8,
    max_length=256,
    use_cpu=True,
    bf16=False,                      # TRL defaults to bf16=True
    activation_checkpointing=False,  # TRL defaults to True
    report_to="none",
)
policy = PeftModel.from_pretrained(base, "labs/week_17/output/adapters/triage-v1", is_trainable=True)
trainer = DPOTrainer(model=policy, args=args, train_dataset=dpo_data,
                     eval_dataset=dpo_data.select(range(8)), processing_class=tok)
```

Two TRL 1.x details matter here. `DPOConfig` has `max_length`, but no longer has a separate `max_prompt_length`. And when you pass a `PeftModel` that already has a trainable adapter and no `ref_model`, TRL loads a second copy of that adapter, named `ref`, as the frozen reference. Evaluate before training:

```text
ours: mean log p(chosen)=-1.1251  mean log p(rejected)=-1.0808
adapters inside the trainer's model: ['default', 'ref']
TRL : mean log p(chosen)=-1.1251  mean log p(rejected)=-1.0808
TRL step-0 loss=0.6931  reward margin=0.0000
```

**What just happened?** Your sequence log-probabilities match TRL's to four decimal places, so your loss is the loss TRL optimises. The step-0 loss is exactly $\log 2$ and the margin is 0, as the maths predicts. On these 8 pairs, the model slightly *prefers* the rejected answer. Always run this check before training: a template or masking bug shows up here as a mismatch, rather than as a mysteriously bad model an hour later.

### Step 4 — Train (10 min, mostly waiting)

```text
  step  2  loss=0.6836  margin=0.019  reward accuracy=0.50
  step  4  loss=0.6811  margin=0.026  reward accuracy=0.62
  step  6  loss=0.6595  margin=0.072  reward accuracy=0.81
  step  8  loss=0.6813  margin=0.033  reward accuracy=0.62
  step 10  loss=0.6406  margin=0.115  reward accuracy=0.81
  step 12  loss=0.5963  margin=0.211  reward accuracy=0.94
DPO training: 632s
```

**What just happened?** These are TRL's DPO metrics:

- `rewards/margins` is the mean of (chosen reward − rejected reward).
- `rewards/accuracies` is the share of pairs where the chosen answer's implicit reward is higher.

By step 12, the policy ranks the chosen answer higher on 94% of the batch. By every training metric, DPO is working.

### Step 5 — Evaluate on the eval split, then diagnose (15 min)

```text
sft      accuracy=0.765  macro-F1=0.736  (103s)
predicted  bug  docs  feature  question
gold
bug         50     0        6         0
docs         7    17        3         0
feature      0     0       34         0
question     0     0       19        13
sft+dpo  accuracy=0.725  macro-F1=0.676  (88s)
predicted  bug  docs  feature  question
gold
bug         51     3        0         2
docs         2    25        0         0
feature      6    17        9         2
question     0     9        0        23
```

**What just happened?** DPO made the model *worse*: accuracy fell from 0.765 to 0.725 and macro-F1 from 0.736 to 0.676. The confusion matrices show why:

- **It fixed the mistakes it was shown.** The SFT model called 19 questions "feature"; after DPO, it gets 23 of 32 questions right instead of 13, and docs improve from 17 to 25.
- **It overcorrected.** Most rejected answers were `feature`, so DPO learned a shortcut: "say feature less". Feature recall collapsed from 34 of 34 to 9 of 34, and most of those issues went to `docs`.

With a one-token answer, lowering the probability of `feature` on 23 pairs lowers it *everywhere*. Reward accuracy on the training pairs rose to 0.94 while the task metric fell. That's the most important lesson of the day: **preference metrics measure agreement with the pairs, not quality on the task.**

How you'd fix it, in the order to try:

1. **Balance the pairs.** Cap how often each label appears as `rejected`, and include pairs where `feature` is the chosen answer, so the model can't learn the shortcut.
2. **Add an SFT term**, with `loss_type=["sigmoid", "sft"]`, to anchor the chosen answers.
3. **Lower the learning rate, train for fewer steps, and evaluate at checkpoints** on a held-out split. Pick the checkpoint by task metric, not by DPO loss.
4. **Clean the pairs.** Drop the 6 pairs with noisy gold labels (Day 99 shows how to find them without the answer key).

> **In production:** for classification-like tasks with ground truth, SFT on more and cleaner data usually beats DPO. Use preference tuning where "better" is real but hard to write down, such as tone, helpfulness, refusing safely, or format. Then evaluate on the task with a frozen eval set, never on the preference pairs alone.

## Reflect (15 min)

### Check your understanding

1. Why is the DPO loss exactly $\log 2$ at step 0?
2. What does $\beta$ control, and what would you expect if you set it to 0.01?
3. Name two things RLHF with PPO needs in memory that DPO doesn't.
4. Your DPO run shows reward accuracy 0.94 on training pairs. Why isn't that enough to ship?
5. Why are hard negatives mined from the model's own mistakes more useful than random wrong labels, and what's the risk?

<details>
<summary>Answers</summary>

1. The policy starts as a copy of the reference, so every log-ratio is 0, both implicit rewards are 0, and the loss is $-\log \sigma(0) = \log 2$.
2. How far the policy may move from the reference: it's the strength of the implicit KL penalty. A smaller $\beta$ lets the policy drift further for the same loss, which makes overcorrection like Step 5's more likely.
3. Any two of: a separate reward model, a value (critic) model, and generation inside the training loop. DPO needs only the policy and a reference, and with LoRA the reference is just the base with the adapter disabled or a frozen copy of the adapter.
4. It only says the policy agrees with the pairs it was trained on. It says nothing about the eval split, about labels missing from the pairs, or about shortcuts like "say feature less". You need the task metric on frozen eval data.
5. They target exactly where the model is confidently wrong, so each pair carries a lot of signal. The risk is that the model's mistakes aren't balanced, so the pairs carry a skewed label distribution, which DPO turns into a shortcut.

</details>

### Journal prompt

Think of an LLM feature at work where people complain about the *style* of answers rather than their correctness. Sketch how you'd collect 500 preference pairs for it. Who judges, what makes an answer "chosen", and how would you check the pairs aren't skewed?

### Study with NotebookLM

Add to your **Week 18** notebook: this session file; the [DPO paper](https://arxiv.org/abs/2305.18290); the [InstructGPT paper](https://arxiv.org/abs/2203.02155); the [TRL DPO Trainer documentation](https://huggingface.co/docs/trl/dpo_trainer).

Prompts:

- "Walk me through the DPO derivation step by step, from the KL-regularised reward objective to the final loss."
- "Compare DPO, IPO, KTO, ORPO and GRPO: what data each needs, and when I'd pick each."
- "Quiz me on reading DPO training logs: rewards/margins, rewards/accuracies and logps."

## Stretch goals (optional)

1. **Balanced pairs.** Re-mine with at most 12 pairs per rejected label, and add low-margin pairs where `feature` is chosen. Does DPO now beat the SFT adapter on eval?
2. **Add the SFT term.** Retrain with `loss_type=["sigmoid", "sft"]` and `loss_weights=[1.0, 1.0]`. Plot `logps/chosen` over steps for both runs.
3. **Write a reward model.** Train TRL's `RewardTrainer` on the same pairs (with `AutoModelForSequenceClassification` and `num_labels=1`), then check whether its scores rank gold labels above wrong ones on the eval split.

## Further reading

- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (2023).
- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022): the InstructGPT RLHF recipe.
- Hugging Face TRL, [DPO Trainer](https://huggingface.co/docs/trl/dpo_trainer) and [dataset formats](https://huggingface.co/docs/trl/dataset_formats).
- Lambert, [Reinforcement Learning from Human Feedback](https://rlhfbook.com/): a free, up-to-date book on the whole field.
- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024): introduces GRPO.

## New terms

preference data (chosen / rejected pairs), RLHF (reinforcement learning from human feedback), reward model, Bradley–Terry model, PPO (Proximal Policy Optimization), KL penalty, reference model, reward hacking, DPO (Direct Preference Optimization), implicit reward, β (DPO temperature), hard negative, RLAIF (reinforcement learning from AI feedback), GRPO (Group Relative Policy Optimization), RLVR (reinforcement learning with verifiable rewards), KTO / IPO / ORPO
