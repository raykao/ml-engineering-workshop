# ML Engineering Workshop

A self-paced, hands-on course that takes an experienced cloud-native / infrastructure engineer from
"new to machine learning" to **creating, training, evaluating, packaging and serving models**.
You'll understand the whole stack: from the math inside a training loop to a quantized model
served from GPU Kubernetes, with evals gating every release in CI.

> **Who it's for:** written for a GitHub Solutions Engineer and former Microsoft Global Black Belt
> in Cloud Native / Core Infrastructure. Kubernetes, containers, CI/CD and cloud are assumed
> knowledge and used as anchors for analogies. ML concepts, math and vocabulary are explained from
> first principles.

## At a glance

| | |
| --- | --- |
| **Length** | 24 weeks (6 months) · 5 sessions a week · ~2 hours a session · 120 sessions |
| **Shape of a session** | 10 min warm-up → 40 min *Learn* (concepts) → 55 min *Build* (lab) → 15 min *Reflect* |
| **Phase 1 (Months 1–3)** | Classical and deep learning models, MLflow, DVC, GitHub Actions, Databricks, ONNX, serving on Kubernetes, evals and monitoring |
| **Phase 2 (Months 4–6)** | Transformers and LLMs from scratch, fine-tuning (LoRA, DPO), LLM evals, quantization, GGUF, llama.cpp, Ollama, vLLM, GPU infrastructure |
| **Compute** | Laptop CPU for Month 1; a cloud GPU (Colab, Databricks or Azure) for parts of Months 2–6 |

The original ask was 3 months. [SYLLABUS.md](SYLLABUS.md#why-6-months-not-3) explains why the end
goal needs about 6. Phase 1 alone is still a complete, useful skill set.

## Start here

1. Read [SYLLABUS.md](SYLLABUS.md) for the full course map: what you learn each month and week,
   and the title of every daily session.
2. Keep [GLOSSARY.md](GLOSSARY.md) open in a tab. Every new term is bolded in the sessions and
   defined there in plain English.
3. Set up the reference labs:

   ```bash
   # Install uv (https://docs.astral.sh/uv/) if you don't have it, then:
   uv sync                     # creates .venv with the pinned Month 1 dependencies
   uv run pytest labs          # runs the reference lab tests
   ```

4. Read the [Month 1 overview](course/month-01-foundations/README.md), then begin with
   [Day 1 — The ML landscape for an infrastructure engineer](course/month-01-foundations/week-01-orientation-and-tooling/day-001-the-ml-landscape.md).

## Repository layout

```text
.
├── SYLLABUS.md                 # 6-month plan: months → weeks → daily sessions
├── GLOSSARY.md                 # plain-English definitions of every new term and acronym
├── course/
│   └── month-01-foundations/   # Month 1 overview + 20 full sessions (Days 1–20)
├── labs/
│   ├── common/                 # shared dataset generator and loaders
│   └── week_01 … week_04/      # reference solutions for each session's Build section
└── docs/
    └── authoring-guide.md      # how sessions are written (use it to extend Months 2–6)
```

## How to use this course

- **Do the labs in your own repository.** On Day 2 you create `ml-lab`, your portfolio repo. The
  `labs/` folder here holds the *reference solutions*: try first, then compare.
- **Use NotebookLM (now called Gemini Notebook) as a study partner.** Each session ends with sources to add and prompts to
  run (Audio Overviews, quizzes, "explain this like I'm an infra engineer"). Day 5 sets this up.
- **Use GitHub Copilot for boilerplate, not for understanding.** Write the core of each lab
  yourself the first time, especially the from-scratch math in Week 2.
- **Keep a learning journal.** Five minutes at the end of every session. It's what you'll feed back
  into NotebookLM and what you'll use in the monthly retrospectives.

## Content status

| Part | Status |
| --- | --- |
| Syllabus, glossary, authoring guide | Complete |
| [Month 1](course/month-01-foundations/README.md) (Days 1–20) sessions + reference labs | Complete |
| [Month 2](course/month-02-deep-learning/README.md) (Days 21–40) sessions + reference labs | Complete |
| [Month 3](course/month-03-shipping-models/README.md) (Days 41–60) sessions + reference labs | Complete |
| [Month 4](course/month-04-transformers-and-llms/README.md) (Days 61–80) sessions + reference labs | Complete |
| [Month 5](course/month-05-fine-tuning-and-evals/README.md) (Days 81–100) sessions + reference labs | Complete |
| [Month 6](course/month-06-efficient-inference-and-serving/README.md) (Days 101–120) sessions + reference labs | Complete |
