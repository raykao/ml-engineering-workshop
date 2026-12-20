# Day 82 — Synthetic data generation and filtering; data licensing

> **Month 5 · Week 17 · Session 82 of 120** · ~2 hours
> **Prerequisites:** Day 81 (the issue-triage dataset, near-duplicate detection with shingles and Jaccard similarity); Day 12 (baselines and fair comparisons); Month 4 (sampling with temperature and top-p)
> **You will leave with:** a generate → filter pipeline for synthetic training data that records why each candidate was rejected, an honest measurement of whether synthetic data helped, and a licensing checklist for every dataset and model you fine-tune with

## Learning objectives

- **Compare** templated (rule-based) generation with LLM-based generation in terms of cost, control, diversity and noise.
- **Build** a filter pipeline (format, length, PII and secrets, near-duplicates, label consistency) that records a reject reason for every candidate.
- **Evaluate** whether synthetic data actually helps, using a comparison that doesn't leak extra real data.
- **Explain** why frontier-model terms of service, open-model licences and personal-data law constrain what you can generate, train on and ship.
- **Describe** model collapse and the habits that prevent it.

## Session plan

| Time | Block | Activity |
| --- | --- | --- |
| 0:00–0:10 | Warm-up | Recall questions from Day 81 |
| 0:10–0:50 | Learn | Why synthetic data; templated vs LLM generation; filtering; evaluating the effect; licensing and terms |
| 0:50–1:45 | Build | Templated generator, few-shot generation with SmolLM2, the filter pipeline, a fair before/after comparison |
| 1:45–2:00 | Reflect | Check your understanding + journal + NotebookLM |

## Warm-up (10 min)

1. On Day 81, which near-duplicate edits did the dataset generator plant, and which detector caught them?
2. You have 40 labelled examples and a model that's overfitting. Name two things you could do *other than* collecting more labels.
3. What does sampling temperature do to a language model's output distribution? What does top-p (nucleus) sampling do?
4. Why did the Day 81 contamination check use nearest-neighbour Jaccard similarity rather than exact matches?

<details>
<summary>Answers</summary>

1. An appended "+1, same here on OS" line, a lowercased title with "!!" (which becomes an exact match after normalisation), a version bump, and a "Re-filing because…" prefix. Exact hashing of normalised text caught the lowercase variant; shingles with Jaccard similarity (and MinHash with locality-sensitive hashing as the fast approximation) caught the rest.
2. Regularisation (a simpler model, weight decay, early stopping), and data augmentation: creating new training examples from existing ones. Today's topic is the second, at scale.
3. Temperature divides the logits before the softmax: below 1 it sharpens the distribution (more predictable), above 1 it flattens it (more diverse, more errors). Top-p samples only from the smallest set of tokens whose probabilities add up to $p$, cutting off the long tail of unlikely tokens.
4. Leaked items are rarely byte-identical. A copied issue with an extra line or a changed version number is still a leak, and only a similarity measure catches it.

</details>

## Learn (40 min)

### 1. Why generate data at all?

Labelled data is the bottleneck in most fine-tuning projects. **Synthetic data** is training data produced by a program or a model rather than collected from real users. Teams generate it to:

- **Bootstrap** a task before real data exists (a new product with no issue history yet).
- **Fill gaps**: rare classes, rare languages, edge cases your real data barely covers.
- **Teach a format**: JSON outputs, tool calls, refusals (Day 88 does this).
- **Distil** a large model's behaviour into a small one (Day 87).

Synthetic data now sits behind many well-known models. The Self-Instruct paper (Wang et al., 2022) bootstrapped instruction data from 175 seed tasks. Stanford's Alpaca used it to create 52,000 instructions with an OpenAI model. Microsoft's Phi models were trained heavily on synthetic "textbook" data. Hugging Face's own SmolLM models, including the SmolLM2 model you use this month, were trained partly on Cosmopedia, a synthetic corpus.

But synthetic data can't create information out of nothing. A generator can only rearrange what it already knows: the seed examples you give it, plus whatever the generating model learnt in pretraining. Keep that sentence in mind: today's lab shows it with numbers.

> **Infra analogy.** Synthetic data is like a load generator. It's useful for exercising paths that real traffic rarely hits, and for testing before launch. But nobody would size production capacity from synthetic load alone, because synthetic traffic reflects the assumptions of whoever wrote the generator. **Where it breaks:** a synthetic workload that's too regular hides the bursty, messy behaviour of real users. Synthetic issues that are too clean hide the typos, mixed intents and missing details of real ones.

### 2. Two ways to generate

**Templated (rule-based) generation** fills slots in hand-written templates, or applies paraphrase rules to real examples: swap "Steps to reproduce" for "Repro steps", swap one component name for another. It's cheap, deterministic, and the label is right by construction. But diversity is low: every output is a close cousin of a template or a source row.

**LLM-based generation** prompts a model to write new examples. The usual recipe is **few-shot prompting**: show the model two or three real examples of the target label, then ask for a new one, and sample with a temperature around 0.7–1.0 so the outputs differ. More elaborate variants exist:

- **Self-Instruct** grows a pool of tasks: generate new instructions from the pool, filter them, add the survivors back, repeat.
- **Evol-Instruct** (the WizardLM paper, Xu et al., 2023) rewrites instructions to be harder or broader at each round.
- **Persona-driven generation** asks the model to write as different users (a new contributor, a security researcher, a frustrated customer) to widen the style distribution.

LLM generation gives more diverse text. It's also noisier: the model ignores the format, writes the wrong kind of issue, copies its examples, or invents things (including realistic-looking secrets and email addresses).

| | Templated | LLM-generated |
| --- | --- | --- |
| Cost per example | Effectively zero | A model call (cents with an API, seconds of GPU or CPU time locally) |
| Label correctness | Correct by construction | Must be checked |
| Diversity | Low: close to the source rows | Higher, bounded by the model and the prompt |
| Main failure | Near-duplicates of real rows | Wrong format, wrong label, copied examples, invented PII |
| Reproducibility | Seeded and exact | Seeded sampling is reproducible only on the same model, software and hardware |

A tiny local model, like the 135-million-parameter SmolLM2 you use in the lab, is a weak generator. That's deliberate: its failures are easy to see, and the filters you build for it are the same ones you'd run on a frontier model's output, where the failures are rarer and harder to spot.

### 3. Filtering: generation is cheap, filtering is the work

Every serious synthetic-data pipeline generates more than it keeps. Today's filter pipeline runs cheap checks first and records the *reason* for every rejection, so you can debug the generator instead of guessing:

1. **Format.** Can you parse a title and a body? If not, reject. Structured outputs (Day 88) make this step much easier.
2. **Length.** Too short is usually junk; too long is usually rambling or a copy-paste.
3. **PII and secrets.** Reject anything that matches patterns for **personally identifiable information** (PII), such as email addresses, or for credentials, such as GitHub tokens (`ghp_…`) and Amazon Web Services (AWS) access key IDs (`AKIA…`). Models do generate realistic-looking keys, and some of them were memorised from real leaks. Day 95 builds a fuller PII scanner.
4. **Near-duplicates.** Reject candidates too similar (Jaccard similarity at or above a threshold) to the real data *or to candidates already accepted*. Otherwise you're just copying your training set, or the generator is repeating itself.
5. **Label consistency.** Does an independent checker agree that the text matches the label you asked for? In the lab the checker is a term frequency–inverse document frequency (TF-IDF) plus logistic regression classifier trained on real data. In production it's often a larger LLM acting as a judge (Day 93).

Two warnings about step 5. First, the checker shares the blind spots of whatever it was trained on: it accepts candidates that look familiar and rejects unusual but correct ones, which shrinks diversity. Second, if the checker is trained on the *same* data as your final model, the filter quietly bakes that data's biases in twice.

> **Where it breaks.** Filters change the label distribution. If one label's examples are naturally more repetitive (bug reports with stack traces all look alike), the near-duplicate filter removes far more of that label than the others. Always print the label mix *after* filtering, not just the acceptance rate.

### 4. Did it help? Measure it fairly

The only test of synthetic data is a downstream evaluation: train with it and without it, and compare on the *same* real held-out data. Three rules keep that comparison honest:

- **Evaluate on real data only.** Never put synthetic examples in your eval or test set: you'd be measuring how well the model imitates your generator.
- **Hold the real information constant.** If the generator saw real rows that the baseline didn't, the "synthetic" arm has more real data, and any gain may come from that. This is the same leakage mistake as Day 81's contamination, wearing a different hat.
- **Check the label mix and the duplicates** of the augmented set before you train.

In the lab you'll run this comparison twice: once the leaky way, which shows a large gain, and once the fair way, which doesn't.

### 5. Licensing and terms: what you're allowed to do

Before you generate, train or ship, answer three questions: who owns the data, what does the generating model's licence or terms of service allow, and what does the licence of the model you fine-tune require?

**Frontier-model terms of service.** The major API providers all restrict using their outputs to build competing models. In their current terms:

- OpenAI's Services Agreement forbids using output "to develop artificial intelligence models that compete with OpenAI's products and services", with exceptions for models that classify or organise data (such as classifiers and embeddings, if they aren't distributed to third parties) and for fine-tuning through OpenAI's own service.
- Anthropic's Commercial Terms forbid using the services to build a competing product, "including to train competing AI models", unless Anthropic approves.
- Google's Gemini API Additional Terms forbid using the services "to develop models that compete with the Services".

What counts as "competing" is a legal question, not an engineering one. An issue-triage classifier for internal use is a very different case from a general-purpose chat model released publicly. Ask your legal team, keep the terms version you relied on with the dataset, and record which model generated each example. (Stanford released Alpaca for research use only, partly because of the terms of the model that generated its data.)

**Open-model licences.** The licence of the generating model and of the base model you fine-tune both travel with your work:

| Licence | Examples | What it means for you |
| --- | --- | --- |
| Apache License 2.0 | SmolLM2, Qwen3 | Permissive: commercial use, modification and redistribution allowed; keep the licence and notices |
| Llama Community License | Llama 3.x | Custom terms: if you distribute a derivative model you must show "Built with Llama" and start its name with "Llama"; very large services (over 700 million monthly active users) need a separate licence; an acceptable-use policy applies |
| Gemma Terms of Use | Gemma | Custom terms with a prohibited-use policy that passes down to derivatives |
| Creative Commons BY-SA / BY-NC | Many datasets (for example, Wikipedia text is CC BY-SA) | BY-SA: derivatives must be shared under the same terms. BY-NC: non-commercial use only |

Read the model card's licence field *and* the licence file; they occasionally disagree, and the file wins.

**Scraped and user-generated data.** GitHub issues are written by their authors, and a repository's open-source licence normally covers its code, not necessarily its issue tracker. GitHub's Acceptable Use Policies allow researchers to use public, *non-personal* information for research (with open-access publications) and archivists to use public information for archiving, and forbid using it for spam or selling personal information. Issues also contain personal data: usernames, email addresses, sometimes names and employers. Under the European Union's General Data Protection Regulation (GDPR) you need a lawful basis for processing personal data, and you must be able to honour deletion requests, which is very hard once data is inside model weights. The safest pattern is to strip PII *before* training.

**Record provenance.** For every dataset, keep a datasheet: source, licence, collection date, generator model and prompt (for synthetic rows), filters applied, and known gaps. The EU AI Act also requires providers of general-purpose AI models to publish a summary of their training content, so provenance is becoming a legal requirement as well as good engineering.

> **In production.** Put a `source` column on every row (`real`, `templated`, `llm:<model>@<version>`) and carry it through every split. When an eval regresses or a licence question arrives, you can filter or remove synthetic rows in minutes instead of rebuilding the dataset from memory.

### 6. Model collapse

**Model collapse** (Shumailov et al., *Nature*, 2024) is what happens when models are trained, generation after generation, on data produced by earlier models: the rare parts of the distribution (the tails) disappear first, and outputs drift towards bland, repetitive text. One round of synthetic augmentation doesn't cause this. Replacing real data with model output, round after round, does. The defences are simple habits:

- Keep real data in every training mix and never discard it in favour of synthetic data.
- Track the source of every row, so you know your synthetic share.
- Measure diversity (distinct n-grams, near-duplicate rate) of the training set over time.

## Build (55 min)

The reference solution is [`labs/week_17/day_082_synthetic_data.py`](../../../labs/week_17/day_082_synthetic_data.py), the reusable code is [`labs/week_17/synth.py`](../../../labs/week_17/synth.py) and its tests are [`labs/week_17/test_synth.py`](../../../labs/week_17/test_synth.py).

```bash
uv run python labs/week_17/day_082_synthetic_data.py
uv run pytest labs/week_17/test_synth.py -q
```

It needs Day 81's clean splits (`labs/week_17/output/data/`). It takes about 2 minutes on CPU, most of it in the LLM generation step (80 seconds in the reference run).

### Step 1 — A templated generator (12 min)

Write `templated_variants(df, n, seed)` in `synth.py`. For each of `n` draws, pick a random real row (with a seeded `random.Random`), then:

- Apply paraphrase rules: a dictionary mapping phrases from the generator's templates (`"Steps to reproduce"`, `"It would be great if"`) to lists of alternatives.
- Swap the first component name you find (`"CLI"`, `"dashboard"`, …) for a new one (`"GraphQL API"`, `"audit log"`, …) in both title and body.
- Keep the label, and set `source="templated"`.

Then write `filter_candidates(cands, reference, judge)` with the five filters from Learn section 3, in that order, storing a `reject_reason` column (`None` means accepted). Compare each candidate's shingles against the reference rows *and* the candidates already seen. Run 200 templated candidates against the full training split:

```text
== 1. Templated generation ==
candidates: 200 | outcome: {'near_duplicate': 105, 'accepted': 92, 'label_mismatch': 3}
example accepted: 'Typo in Getting started page' -> docs
```

**What just happened?** More than half of the templated candidates are near-duplicates (Jaccard similarity of at least 0.7) of a real issue or of each other. That's the nature of rule-based generation: a variant with one phrase and one component changed still shares most of its 5-word shingles with its source. The label checker barely objects, because the labels are right by construction.

### Step 2 — Few-shot generation with a small local model (15 min)

Write `llm_generate(tok, model, label, n, examples, seed)`:

- Build a chat with two real examples of `label` as user/assistant turns (the user turn is the instruction, the assistant turn is a `Title: …\nBody: …` issue), then the instruction again. Add a one-line hint per label ("Ask for a new capability that does not exist yet").
- Render it with `apply_chat_template(..., add_generation_prompt=True)` and sample with `temperature=0.9`, `top_p=0.95`, under `torch.manual_seed(seed)`.
- Return the raw replies; `filter_candidates` parses them with a regular expression.

Generate 8 candidates per label with SmolLM2-135M-Instruct and filter them against the training split:

```text
== 2. LLM generation with SmolLM2-135M-Instruct (few-shot, T=0.9) ==
generated 32 candidates in 80s
outcome: {'accepted': 16, 'label_mismatch': 12, 'format': 3, 'near_duplicate': 1}
  [format] asked for bug: Title: Invalid request sent from a machine with IP 10.1.3.22. How should this issue be resolved? |  | We are currently on a network with an IP of 10.1.3.22. We
  [label_mismatch] asked for bug: Title: Why was the DNS resolve failed due to a typo in my DNS resolver settings? | Body: I have added two lines of code. Shouldn't be on? |  | We run two replic
  [accepted] asked for feature: Title: A more modern, responsive, and optimized UI for the feature request | Body: I have reviewed the documentation and it states that this is not possible yet
```

**What just happened?** Half the candidates survived. The rejections are the classic LLM failure modes. The format failure dropped the `Body:` marker. The label mismatch was asked for a bug and wrote something closer to a question ("Why was…?"): the checker caught it. Notice the accepted example: it's on-format and plausibly a feature request, but it's also generic and a little odd. A filter can remove what's broken; it can't make what's left good. A frontier model would pass far more candidates, and you'd need a stronger checker (an LLM judge, Day 93) to find its subtler mistakes.

Your exact samples can differ from the reference run if your PyTorch version or CPU differs: seeded sampling is reproducible only on the same software and hardware.

### Step 3 — A fair test of whether synthetic data helps (18 min)

Simulate the small-data situation where augmentation is most tempting: keep only 40 real training issues (10 per label, `groupby("label").sample(10, random_state=0)`). Train the same TF-IDF + logistic regression classifier on different mixes and evaluate each on Day 81's clean *real* eval split:

- **Baseline:** the 40 real rows.
- **Comparison A:** the 40 rows plus 200 templated variants *of the whole 723-row training split*.
- **Comparison B:** the 40 rows plus 200 templated variants *of the 40 seed rows only*, unfiltered and filtered. For B, fit the label checker on the 40 seed rows too, and loosen the near-duplicate threshold to 0.9 (at 0.7, almost nothing made from 40 rows survives).
- **Ceiling:** all 723 real rows.

```text
== 3. Does synthetic data help a small-data classifier? ==
  40 real (baseline)                     n=  40  acc=0.846  macro-F1=0.827
  A: + 200 variants of all 723 rows      n= 240  acc=0.926  macro-F1=0.923
  B: + 200 variants of the 40 seeds      n= 240  acc=0.772  macro-F1=0.761
  B: + filtered variants of the seeds    n=  94  acc=0.799  macro-F1=0.793
  all real (723)                         n= 723  acc=0.953  macro-F1=0.955
B filter outcome: {'near_duplicate': 76, 'label_mismatch': 70, 'accepted': 54} | kept label mix: {'bug': 9, 'feature': 26, 'docs': 9, 'question': 10}
wrote output/data/synthetic_candidates.jsonl
```

**What just happened?** Comparison A looks like a great result: +8 points of accuracy from "synthetic" data. But A's variants were made from up to 200 different real issues the baseline never saw. It's real data in disguise, and the gain belongs to those rows, not to the generator. Comparison B is the honest test, and there the synthetic data *hurt* (0.846 → 0.772). Paraphrasing 40 issues adds no new information. It just repeats those 40 issues five times over, with component names that never occur in the real data, and the classifier overfits to them. Filtering removes the worst of the damage (0.799), but it also skews the label mix: 26 of the 54 survivors are feature requests. The pattern held when we drew different 40-row samples (`random_state` 1 and 2): unfiltered variants of the seeds lowered accuracy every time, and filtered variants at best matched the baseline. Try it yourself by changing `random_state`.

The lesson isn't "synthetic data never helps". It helps when the generator brings knowledge your seed data lacks: a stronger model that knows what real bug reports in other projects look like, or templates written by someone who studied many real issues. When it does help, only a fair comparison will tell you.

### Step 4 — Save candidates with provenance (5 min)

The lab writes every candidate (templated and LLM, accepted and rejected) to `output/data/synthetic_candidates.jsonl`, with its `source`, `label`, `reject_reason` and, for the survivors, `judge_prob`. Open it with pandas and look at the rejected rows of each reason. Reading 20 rejects tells you more about your generator than any aggregate number.

Finally, run the tests. They check that the parser needs both a title and a body, that each filter fires with the right reason (including a fake `ghp_` token), and that templated generation is reproducible for a fixed seed.

## Reflect (15 min)

### Check your understanding

1. Why does the near-duplicate filter compare each candidate against already-accepted candidates as well as the real data?
2. A colleague reports "+8 points from synthetic data" using a setup like Comparison A. What question do you ask first?
3. Your label checker is a fine-tuned copy of the model you're about to train. What's the risk?
4. You want to generate 50,000 training issues with a frontier model's API to train an internal triage classifier. List the three documents you'd read before starting.
5. A dataset on the Hugging Face Hub is licensed CC BY-NC 4.0. Can you use it to fine-tune a model your company sells access to?
6. Why is it better to strip PII before training than to filter the model's outputs afterwards?

<details>
<summary>Answers</summary>

1. Generators repeat themselves. Without the check, one prompt can yield ten near-identical candidates, which over-weight one example in training just as Day 81's planted duplicates would.
2. "What real data did the generator see that the baseline didn't?" If the synthetic rows were derived from more real rows than the baseline was trained on, the comparison measures extra real data, not synthesis.
3. It shares the model's blind spots and biases, so the filter accepts what the model already believes and rejects what would teach it something new. The result is a less diverse dataset that confirms the model's existing mistakes.
4. The provider's terms of service (or business agreement) for restrictions on using outputs to train models; your organisation's policy on sending data to that provider (the prompts will include real issues); and the licence or data-processing terms covering the seed issues themselves (who wrote them, do they contain personal data).
5. Not safely. NC (non-commercial) prohibits commercial use, and a paid product is commercial use. Ask legal, or find a dataset with a permissive licence.
6. Once personal data is inside the weights you can't reliably remove it, and output filters miss paraphrases and partial leaks. A deletion request under GDPR would mean retraining. Removing it from the data costs one filter pass.

</details>

### Journal prompt

Think of a classification or extraction task at work where you have fewer than 100 labelled examples. Write down what a generator could know that your examples don't, where that knowledge would come from, and how you'd run a comparison like Comparison B to prove it helped.

### Study with NotebookLM

Add to your **Week 17** notebook: this session file; the [Self-Instruct paper](https://arxiv.org/abs/2212.10560); the [model collapse paper](https://www.nature.com/articles/s41586-024-07566-y); [GitHub's Acceptable Use Policies](https://docs.github.com/en/site-policy/acceptable-use-policies/github-acceptable-use-policies).

Prompts:

- "Compare templated generation, few-shot generation, Self-Instruct and Evol-Instruct in a table: inputs, cost, diversity, typical failure modes."
- "Quiz me with five scenarios that mix model licences and terms of service, and ask whether each use is allowed and what I should check."
- "Explain model collapse to an infrastructure engineer using an analogy, then list three practical safeguards."

## Stretch goals (optional)

1. **Persona prompts.** Add a persona line to the few-shot instruction ("You are a new contributor who is frustrated", "You are a security researcher") and compare the accepted rate and the distinct-bigram ratio of the survivors with and without personas.
2. **Embedding-based dedup.** Replace shingle Jaccard similarity in `filter_candidates` with cosine similarity of sentence embeddings (Month 4) and compare which candidates each method rejects.
3. **A stronger generator.** If you have API access, regenerate 50 candidates per label with a frontier model (after checking its terms), run them through the same filters, and repeat Comparison B. Does a generator that knows more about real issues change the result?

## Further reading

- Wang et al., [Self-Instruct: Aligning Language Models with Self-Generated Instructions](https://arxiv.org/abs/2212.10560) (2022).
- Xu et al., [WizardLM: Empowering Large Language Models to Follow Complex Instructions](https://arxiv.org/abs/2304.12244) (2023): Evol-Instruct.
- Gunasekar et al., [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644) (2023): the phi-1 synthetic-data recipe.
- Hugging Face, [Cosmopedia: how to create large-scale synthetic data for pre-training](https://huggingface.co/blog/cosmopedia) (2024).
- Shumailov et al., [AI models collapse when trained on recursively generated data](https://www.nature.com/articles/s41586-024-07566-y), *Nature* (2024).
- Gebru et al., [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) (2018).
- [OpenAI Services Agreement](https://openai.com/policies/services-agreement/), [Anthropic Commercial Terms](https://www.anthropic.com/legal/commercial-terms), [Gemini API Additional Terms of Service](https://ai.google.dev/gemini-api/terms): read the current versions yourself.

## New terms

synthetic data, data augmentation, templated generation, few-shot prompting, Self-Instruct, Evol-Instruct, persona-driven generation, label-consistency filter, reject reason, data provenance, datasheet (for datasets), terms of service (ToS), permissive licence, copyleft (share-alike), model collapse
