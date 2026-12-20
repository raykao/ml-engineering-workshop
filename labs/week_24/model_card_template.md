# Model card: {{model_name}} {{version}}

<!--
Capstone model card template (Mitchell et al. 2019, "Model Cards for Model Reporting",
https://arxiv.org/abs/1810.03993, with an operations section). Double-brace fields are filled by
labs/week_24/day_118_package.py from the eval reports; every "TODO" is for you to write.
-->

> **Release:** {{version}} · **File:** `{{model_file}}` ({{file_mib}} MiB, {{quantization}}) ·
> **sha256:** `{{sha256}}` · **Card generated:** {{date}}

## 1. Model details

- **What it does:** labels a new GitHub issue as `bug`, `feature`, `question` or `docs`.
- **Base model:** `{{base_model}}` (revision `{{base_revision}}`), Apache-2.0.
- **Adaptation:** LoRA (rank {{lora_r}}, top {{top_layers}} layers), {{train_steps}} steps on
  {{train_n}} generated issues, merged into the base weights, converted to GGUF and quantized
  to {{quantization}} with llama.cpp {{llama_cpp_tag}}.
- **Prompt contract:** system prompt `{{system_prompt}}`; user message
  `Title: <title>\nBody: <body>`; output is exactly one label. Any other prompt is untested.
- **Owner / contact:** TODO

## 2. Intended use

- **Primary use:** suggest a first label for new issues so they reach the right queue sooner.
- **Out of scope:** TODO (e.g. closing issues automatically; security reports; non-English).

## 3. Evaluation data

Two hand-written test sets that were never trained on (80 issues, 20 per label):
`test_a` (clear wording) and `test_b` (harder wording). Training data was generated from
templates and checked for n-gram overlap with both (max 4-gram overlap {{max_overlap}}).

## 4. Results (free generation, exact label match)

| Model | Accuracy (95% CI) | Macro-F1 | Min class recall | Format compliance |
| --- | --- | ---: | ---: | ---: |
| Keyword rules (previous process) | {{kw_accuracy}} | {{kw_macro_f1}} | {{kw_min_recall}} | 1.000 |
| Merged HF model (FP32) | {{hf_accuracy}} | {{hf_macro_f1}} | {{hf_min_recall}} | {{hf_format}} |
| **This release ({{quantization}})** | **{{q_accuracy}}** | {{q_macro_f1}} | {{q_min_recall}} | {{q_format}} |

Capability regression vs the base model: WikiText-2 perplexity ×{{ppl_ratio}}; multiple-choice
accuracy {{base_mc}} → {{tuned_mc}}.

## 5. Limitations and risks

TODO (template-generated training data; 80 test items means roughly ±7 points of uncertainty;
English only; what happens with issues that fit two labels?).

## 6. Operations

| Item | Value |
| --- | --- |
| Serve | `llama-server -m model.gguf --alias triage` (OpenAI-compatible) |
| Post-deploy gate | `python -m labs.week_24.post_deploy_gate --base-url <url>` |
| Verify signature | `model_signing verify ...` (see release notes) |
| Rollback | previous release digest; `kubectl rollout undo deploy/triage-server` |
