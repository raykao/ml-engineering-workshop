# Day 74 — The LLM training pipeline: pretraining → SFT (supervised fine-tuning) → RLHF (reinforcement learning from human feedback) / DPO

> **Month 4 · Week 15 · Session 74 of 120** · ~2 hours
> **Prerequisites:** Day 62 (cross-entropy and log-probabilities), Day 67 (training your GPT), Day 69 (pretraining compute and data), Day 71 (chat templates)
> **You will leave with:** a clear map of how a raw text predictor becomes a helpful assistant; the loss functions behind supervised fine-tuning (SFT), reward models, RLHF and direct preference optimization (DPO), each written in a few lines and checked numerically; and first-hand evidence from your own tiny GPT of what preference tuning buys and what it costs. Month 5 runs these stages at scale; today is about understanding them.

## Learning objectives

- **Describe** the stages from pretraining to a deployed chat model, what data each uses, and what each changes in the model's behaviour.
- **Build** an SFT training example with prompt masking and **verify** your loss against transformers'.
- **Explain** reward modelling with the Bradley–Terry model, and the KL-regularised objective RLHF optimises.
- **Derive** the intuition behind DPO and **run** it on your Week 14 GPT.
- **Identify** the main failure modes: reward hacking, the alignment tax and over-optimisation.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions on base models, log-probabilities and chat templates |
| 0:10–0:50 | Learn | The pipeline; pretraining and mid-training; SFT; reward models and RLHF; DPO; RL with verifiable rewards; what each stage changes |
| 0:50–1:45 | Build | An SFT example with masking; scoring answers by log-probability; the preference losses by the numbers; DPO on your tiny GPT |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. Your Day 67 GPT was trained only on Shakespeare. If you prompt it with a question, what does it do?
2. What does the log-probability of a sequence equal, in terms of per-token probabilities?
3. On Day 71, SmolLM2-135M-Instruct's model card listed a `base_model`. What was it, and what's the difference?
4. Cross-entropy loss with `ignore_index=-100`: what happens to positions whose label is -100?

<details>
<summary>Answers</summary>

1. It continues the text in the style of its training data: more Shakespeare-like characters. It has no notion of "answering"; it only predicts what comes next.
2. The sum of the log-probabilities of each token given everything before it: log p(y) = Σₜ log p(yₜ | y₍<t₎). Products of probabilities become sums of logs.
3. `HuggingFaceTB/SmolLM2-135M`, the **base model**: pretrained on web text, code and maths, but not tuned to follow instructions or use the chat format. The Instruct model is the base after post-training.
4. They contribute nothing to the loss or the gradient, and the mean is taken only over the other positions.

</details>

## Learn (40 min)

### 1. The pipeline at a glance

```text
 pretraining              mid-training           SFT                     preference tuning
 trillions of tokens  ->  curated, long-context  ->  demonstrations   ->  comparisons / rewards
 of web, code, books      high-quality data          (prompt, ideal          RLHF (reward model + PPO),
                                                      response)              DPO, RL on verifiable tasks
 = base model             = stronger base model    = instruction-following  = assistant / chat model
```

| Stage | Data | Scale (typical) | What it changes |
| --- | --- | --- | --- |
| **Pretraining** | Raw text: web, code, books, maths | 10¹²–10¹³+ tokens, 10²³–10²⁵+ FLOPs (Day 69) | Knowledge, language, reasoning ability: almost everything the model *can* do |
| **Mid-training** (annealing) | Smaller, higher-quality mix; long documents | Billions to hundreds of billions of tokens | Sharpens quality, extends context length |
| **SFT** | (prompt, response) demonstrations in the chat format | 10⁴–10⁶ examples | Format and behaviour: answering, following instructions, the chat template, tone |
| **Preference tuning** | Pairs of responses with a preference, or a reward signal | 10⁴–10⁶ comparisons | Which of the many things it could say it prefers: helpfulness, harmlessness, style, refusals |

The proportions matter. Pretraining is well over 95% of the compute. Post-training (everything after pretraining) is small in FLOPs, but it decides whether users experience the model as useful. A base model is a **document completer**: ask it a question and it might continue with three more questions, because that's what a page of questions looks like.

### 2. Pretraining and mid-training

You did pretraining on Days 66–69: next-token prediction on raw text. At scale, the engineering is in the data (Day 69): filtering, deduplication, mixture and decontamination from evaluation sets.

Many recent model reports describe a **mid-training** or **annealing** phase. Near the end of pretraining, the learning rate decays while the mixture shifts towards high-quality sources (curated maths, code, textbooks, instruction-like data), and the context length is extended with long documents. The Llama 3 paper, for example, extends context from 8K to 128K tokens in a final continued-pretraining stage (Day 75).

### 3. Supervised fine-tuning (SFT)

SFT is ordinary next-token training on conversations rendered with the chat template, with one twist: **only the assistant's tokens are scored**. The prompt (system message, user turn, template markers) is context, but you don't want to teach the model to write user questions, so those label positions are set to -100 and ignored by cross-entropy.

```python
def sft_example(prompt_ids, response_ids):
    ids = torch.tensor(prompt_ids + response_ids)
    labels = torch.tensor([-100] * len(prompt_ids) + response_ids)
    return ids, labels
```

The data are demonstrations: human-written or model-generated ideal responses. InstructGPT used about 13,000 training prompts. The LIMA paper (2023) showed that just 1,000 carefully chosen examples produced a strong assistant. That supports the "superficial alignment hypothesis": a model's knowledge comes from pretraining, and SFT mostly teaches it which format and style to use. Quality and diversity beat quantity. Month 5 (Days 81–84) covers SFT datasets and parameter-efficient fine-tuning in depth.

### 4. Reward models and RLHF

Demonstrations are expensive to write and cap the model at the demonstrator's quality. *Comparing* two responses is easier for people than writing an ideal one. RLHF, as in InstructGPT (Ouyang et al., 2022), uses comparisons in two steps.

**Step 1: train a reward model.** Labellers rank several sampled responses to the same prompt. A **reward model** (the SFT model with its output head replaced by a single scalar output) is trained so the preferred response y_w scores higher than the dispreferred y_l. The **Bradley–Terry model** says the probability that y_w is preferred is σ(r(x, y_w) − r(x, y_l)), where σ is the sigmoid. Maximising the likelihood of the labels gives the loss:

```text
L_RM = −log σ( r(x, y_w) − r(x, y_l) )
```

It's ln 2 ≈ 0.693 when the two scores are equal, and approaches 0 as the preferred response's score pulls ahead.

**Step 2: optimise the policy against it with reinforcement learning (RL).** The SFT model (now called the **policy**) generates responses, the reward model scores them, and an RL algorithm, usually PPO (proximal policy optimization), updates the policy to earn higher rewards. Unconstrained, the policy would find outputs the reward model over-rates but humans don't like. This is **reward hacking**: the reward model is only an approximation of human judgement, and optimising hard against an approximation exploits its errors. So the reward is penalised by how far the policy drifts from the SFT model (the **reference**):

```text
maximise  E[ r(x, y) ]  −  β · KL( π(y|x) ‖ π_ref(y|x) )
```

Here KL (Kullback–Leibler) divergence measures how different two probability distributions are, and β sets the strength of the leash. InstructGPT also mixed pretraining gradients back in ("PPO-ptx") to limit the **alignment tax**: performance on standard NLP (natural language processing) benchmarks that drops as the model is tuned for preferences.

RLHF works, and it's what made ChatGPT feel different from GPT-3. But it's heavy machinery: four models in memory (policy, reference, reward model and PPO's value model), sampling inside the training loop, and notoriously finicky hyperparameters.

### 5. Direct preference optimization (DPO)

DPO (Rafailov et al., 2023) gets the same objective without a separate reward model or RL loop. The key observation is that the KL-regularised objective above has a closed-form optimal policy:

```text
π*(y|x) ∝ π_ref(y|x) · exp( r(x, y) / β )
```

Rearranged, any policy implies a reward: r(x, y) = β · log(π(y|x) / π_ref(y|x)) + (a term that depends only on x). Substitute this **implicit reward** into the Bradley–Terry loss. The x-only term cancels in the difference, leaving a loss on the policy's own log-probabilities:

```text
L_DPO = −log σ( β · [ (log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x)) ] )
```

In words: raise the probability of the preferred response *relative to the reference* more than you raise the dispreferred one's. It's a supervised loss on a fixed dataset of pairs. You need the policy and a frozen reference (whose log-probabilities can even be precomputed), and nothing else. At initialisation the policy equals the reference, so the bracket is 0 and the loss is exactly ln 2.

DPO and its variants became the default preference-tuning method for open models; the Llama 3 paper uses DPO rather than PPO (Day 75). Month 5 (Day 86) runs it at scale with TRL.

### 6. RL with verifiable rewards

For tasks with checkable answers (maths with a known result, code with unit tests), you don't need a learned reward model: the reward is simply whether the answer is right. **RL with verifiable rewards** (RLVR) trains the model to produce long chains of reasoning that end in correct answers. DeepSeek's GRPO algorithm (group relative policy optimization, introduced with DeepSeekMath in 2024) estimates advantages by comparing several sampled answers to the same question, dropping PPO's value model. DeepSeek-R1 (January 2025) showed that large-scale RL of this kind produces strong "reasoning" models. Most 2025–26 frontier open models include a reasoning-RL stage after SFT and preference tuning.

### 7. What each stage can and can't do

- **Knowledge comes from pretraining.** Post-training can make a model say what it knows more reliably, but it can't add much knowledge. Fine-tuning new facts in tends to increase hallucination. Day 78 returns to this: to add knowledge, use retrieval.
- **SFT teaches format and behaviour cheaply.** It's the stage you'll use most (Month 5).
- **Preference tuning shapes choices among plausible outputs.** It's powerful, and it's easy to over-optimise. You'll see that happen in Build Step 4.
- **The tax is real but manageable.** KL regularisation, mixing in pretraining data, and stopping early are the standard defences.

## Build (55 min)

The losses are in [`labs/week_15/training_pipeline.py`](../../../labs/week_15/training_pipeline.py) and the script is [`labs/week_15/day_074_training_pipeline.py`](../../../labs/week_15/day_074_training_pipeline.py).

```bash
uv run python labs/week_15/day_074_training_pipeline.py
```

It uses SmolLM2-135M-Instruct (cached from Day 71) and your Week 14 checkpoint, and takes 2–4 minutes on CPU.

### Step 1 — An SFT example, with masking (10 min)

Render a system and user message with `add_generation_prompt=True` (the prompt), and the full conversation including the assistant's answer. Check that the prompt is an exact prefix of the full conversation, then mask it:

```text
SFT example: 45 tokens, 28 masked prompt tokens, 17 scored
scored text: 'It spreads incoming requests across several servers so no single one is overloaded.<|im_end|>\n'
loss (transformers, labels=) 3.0917 | ours 3.0917 | if the prompt were scored too 2.5617
```

**What just happened?**

- **Only the answer is scored**, and that includes the closing `<|im_end|>`. Scoring the end-of-turn token teaches the model to *stop*. Forget it, and your fine-tuned model rambles on into an invented next user turn.
- **Our loss equals transformers' own `labels=` loss** to four decimals. transformers shifts labels by one position internally and ignores -100, exactly as `causal_lm_loss` does. That's worth knowing: when you pass `labels`, *don't* shift them yourself.
- **Scoring the prompt too would give a lower loss** (2.56): the system-prompt boilerplate is easy to predict. It would also waste training signal on text you don't want generated.
- **The prefix property can fail.** For some templates (for example ones that insert dates or strip whitespace), rendering the prompt alone and rendering the full conversation don't produce a matching prefix. That's why the script asserts it.

### Step 2 — Scoring answers by log-probability (10 min)

`sequence_logprob` sums log p(token) over the scored positions. That sum, for a response given a prompt, is the quantity RLHF and DPO push up and down:

```text
log p('The capital of France is Paris.'    | 'What is the capital of France?') =   -1.49
log p('The capital of France is Lyon.'     | 'What is the capital of France?') =  -12.02
log p('Paris.'                             | 'What is the capital of France?') =  -11.95
log p("I don't know."                      | 'What is the capital of France?') =  -21.14
```

**What just happened?**

- The model strongly prefers the correct full sentence. "Lyon" costs about 10.5 nats more (e^10.5 ≈ 36,000 times less likely).
- The bare "Paris." is almost as unlikely as the wrong answer. It's correct but in a style SFT taught the model not to use: this model answers in full sentences.
- Log-probability mixes correctness, style and length, which is one reason preference data, not likelihood alone, is used to say which answer is *better*.

### Step 3 — The preference losses by the numbers (5 min)

```text
reward-model loss per pair (r_chosen - r_rejected = 2, 0, -2): [0.1269, 0.6931, 2.1269]
DPO loss when policy == reference: 0.6931 (ln 2 = 0.6931)
policy raised chosen by 2 nats and lowered rejected by 2: margin 0.40, loss 0.5130
```

**What just happened?**

- The Bradley–Terry loss is −log σ(difference): about 0.13 when the reward model prefers the right answer by 2, ln 2 when it can't tell them apart, and 2.13 when it prefers the wrong one by 2.
- DPO starts at exactly ln 2. Moving the policy's log-probabilities by ±2 nats relative to the reference gives an implicit reward margin of β × 4 = 0.4 (β = 0.1), and the loss falls to 0.513.
- β sets how many nats of change earn a unit of reward. A small β lets the policy move far from the reference; a large one keeps it close.

### Step 4 — DPO on your tiny GPT: teach it to shout (25 min)

You don't have human preferences for Shakespeare, so make some with a rule. Take a random 24-character prompt from the training text and the true next 24 characters as the response. The **chosen** response is the same text in CAPITALS; the **rejected** one is the text as written. A frozen copy of the Week 14 model is the reference. Train 80 steps of DPO (batch 32, β = 0.1, learning rate 5 × 10⁻⁵), tracking:

- the DPO loss
- the mean implicit-reward margin
- how often the chosen response wins (margin > 0)
- the share of capital letters in samples the model generates
- validation loss on ordinary Shakespeare, as a measure of the alignment tax

The core of the loop:

```python
with torch.no_grad():
    ref_w, ref_l = logps(reference, cw, lw), logps(reference, cl, ll)
loss, margin = dpo_loss(logps(policy, cw, lw), logps(policy, cl, ll), ref_w, ref_l, beta=0.1)
```

```text
before DPO: capital letters in samples 7%, val loss 1.695
  sample: 'u had sate\nI parmost is falspison. Be do'
step   1: DPO loss 0.6931, mean margin   0.00, chosen wins   0%, caps share   6%, val loss 1.695
step  10: DPO loss 0.1676, mean margin   1.89, chosen wins 100%, caps share   4%, val loss 1.706
step  20: DPO loss 0.0869, mean margin   2.91, chosen wins 100%, caps share   9%, val loss 1.728
step  40: DPO loss 0.0438, mean margin   3.96, chosen wins 100%, caps share  26%, val loss 1.763
step  80: DPO loss 0.0243, mean margin   4.48, chosen wins 100%, caps share  32%, val loss 1.850
after DPO sample: 'u had satched\nFor may she herest head do'
```

(The step-1 loss and margin are computed before the first update, so they're exactly ln 2 and 0. The other columns are measured after it.)

**What just happened?**

- **The preference was learned.** Capital letters in generated text rose from 7% to 32%. The first sample shown happens to stay lower-case; the share is measured over eight 40-character samples.
- **The pair metrics run ahead of behaviour.** By step 10 the chosen response wins on 100% of training pairs, but the samples haven't changed yet (4% capitals). Relative preference between two given texts is easier to move than what the model actually *generates*. That's why preference-tuned models must be evaluated by sampling from them, not just by reward accuracy on held-out pairs (Month 5).
- **The alignment tax is visible.** Validation loss on ordinary Shakespeare rose from 1.695 to 1.850 as the model drifted from the reference. In an earlier run with a learning rate six times larger (3 × 10⁻⁴), the model ended up shouting 100% of the time, and validation loss had risen to 5.8, worse than the bigram model. Its samples were things like `'US YEET YETH\nIFIISSTIKETHENTESCDADUSTESS'`. That's over-optimisation: the DPO loss was near zero and the model was nearly useless.
- **β and early stopping are the defences.** The KL leash only constrains the policy as tightly as β says, and DPO's loss keeps rewarding larger margins long after the behaviour you wanted has appeared.

## Reflect (15 min)

### Check your understanding

1. What does each stage (pretraining, SFT, preference tuning) mainly contribute? Which uses by far the most compute?
2. In SFT, why are prompt tokens masked with -100, and why must the end-of-turn token *not* be masked?
3. Write the Bradley–Terry reward-model loss, and give its value when the reward model scores both responses equally.
4. Why does RLHF include a KL penalty against the reference model? What happens without it?
5. Explain in two sentences how DPO avoids training a separate reward model.
6. In Build Step 4, the chosen response won on 100% of pairs at step 10, but the capital-letter share hadn't moved. What does that teach you about evaluating preference-tuned models?
7. What's RL with verifiable rewards, and for which tasks does it work?
8. A colleague wants to fine-tune a model on your company's 2,000 internal wiki pages "so it knows our systems". What would you tell them?

<details>
<summary>Answers</summary>

1. Pretraining: knowledge and general capability, and by far the most compute (well over 95%). SFT: format and instruction-following. Preference tuning: which of the possible responses the model prefers (helpfulness, safety, style).
2. Masking: we want the model to learn to produce responses, not to imitate user prompts or template boilerplate. The end-of-turn token must be scored so the model learns when to stop; otherwise generation runs on.
3. L = −log σ(r(x, y_w) − r(x, y_l)). With equal scores, σ(0) = 0.5, so L = ln 2 ≈ 0.693.
4. The reward model is an imperfect proxy for human judgement. Optimising hard against it finds outputs it over-rates (reward hacking), and the model drifts away from fluent, general behaviour. The KL penalty keeps the policy close to the SFT model.
5. The KL-regularised RLHF objective has a closed-form optimum, so any policy defines an implicit reward β·log(π/π_ref). Substituting that into the Bradley–Terry loss gives a supervised loss on the policy's own log-probabilities over preference pairs, with no reward model and no sampling loop.
6. Pair-level metrics (loss, margin, win rate) can saturate long before generation behaviour changes, and can keep "improving" while the model degrades. Evaluate by sampling and scoring real outputs, and track general-capability metrics alongside.
7. RL where the reward is computed by a checker rather than a learned model: does the maths answer match, do the unit tests pass? It works for tasks with verifiable outcomes (maths, code, some formal reasoning) and is how recent "reasoning" models are trained.
8. Fine-tuning is a poor way to add factual knowledge: it's unreliable, tends to increase hallucination, and goes stale when the wiki changes. Retrieval-augmented generation (Day 77) is usually the right tool. Fine-tune if they need a format or behaviour change (Day 78).

</details>

### Journal prompt

Think of a system you've operated that was optimised against a proxy metric: an SLO (service-level objective), a ticket-closure rate, a test-coverage percentage. How did "reward hacking" show up there, and what was the equivalent of the KL leash? Write half a page connecting it to today's Step 4.

### Study with NotebookLM

Add to your **Week 15** notebook: this session file; Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (InstructGPT); Rafailov et al., [Direct Preference Optimization](https://arxiv.org/abs/2305.18290); and Zhou et al., [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206).

Prompts:

- "Walk me through the DPO derivation from the KL-regularised RLHF objective, one equation at a time, and ask me to explain each step back to you."
- "According to the InstructGPT paper, what is the 'alignment tax' and how did the authors reduce it?"
- "Compare the LIMA paper's claims with InstructGPT's. Do they disagree about how much post-training data is needed?"

## Stretch goals (optional)

1. **β sweep.** Rerun Step 4 with β = 0.03 and β = 0.3 at the same learning rate. How do the capital-letter share and the validation-loss increase change? Plot one against the other for each β.
2. **A real reward model.** Train a tiny reward model: your GPT's final hidden state, mean-pooled and passed through a linear layer to a scalar, trained with `reward_model_loss` on the CAPITALS-vs-original pairs. What accuracy does it reach on held-out pairs? Then use it to rank eight samples from the original model (best-of-n sampling, the simplest use of a reward model).
3. **SFT on a format.** Fine-tune your tiny GPT for 200 steps on examples like `Q: <character name>\nA: <first line they speak>`, with prompt masking. Does it learn the format? Does validation loss on plain Shakespeare change?

## Further reading

- Ouyang et al., [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) (2022), InstructGPT.
- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290) (2023).
- Zhou et al., [LIMA: Less Is More for Alignment](https://arxiv.org/abs/2305.11206) (2023).
- Bai et al., [Constitutional AI: Harmlessness from AI Feedback](https://arxiv.org/abs/2212.08073) (2022), using AI feedback instead of human labels.
- Shao et al., [DeepSeekMath](https://arxiv.org/abs/2402.03300) (2024), which introduced GRPO.
- DeepSeek-AI, [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025).
- Gao, Schulman and Hilton, [Scaling Laws for Reward Model Overoptimization](https://arxiv.org/abs/2210.10760) (2022).
- Lambert, [Reinforcement Learning from Human Feedback](https://rlhfbook.com) (online book).

## New terms

base model, pretraining, mid-training (annealing), post-training, supervised fine-tuning (SFT), demonstration data, loss masking (-100 labels), superficial alignment hypothesis, preference data, reward model, Bradley–Terry model, policy, reference model, proximal policy optimization (PPO), KL (Kullback–Leibler) penalty, reward hacking, alignment tax, direct preference optimization (DPO), implicit reward, β (DPO/KL strength), over-optimisation, RL with verifiable rewards (RLVR), group relative policy optimization (GRPO), best-of-n sampling
