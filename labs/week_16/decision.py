"""A rule-of-thumb decision helper: prompting vs RAG vs fine-tuning vs pretraining (Day 78).

It encodes the questions in the Day 78 flowchart so you can argue with them in code. It is a
teaching aid, not an oracle: real decisions also weigh cost, team skills and risk.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Scenario:
    name: str
    knowledge_needed: bool = False        # answers depend on facts the base model doesn't know
    knowledge_changes_often: bool = False  # e.g. docs updated weekly
    needs_citations: bool = False         # users or auditors must see sources
    corpus_tokens: int = 0                # size of the private knowledge
    context_tokens: int = 8_192           # the model's usable context window
    behaviour_gap: bool = False           # format/style/task the model can't do from a prompt
    labelled_examples: int = 0            # input -> ideal output pairs available
    latency_or_cost_critical: bool = False  # e.g. must run a small model at high volume
    no_suitable_base_model: bool = False  # new language/modality/domain no open model covers
    budget_gpu_hours: float = 0.0


@dataclass
class Decision:
    approaches: list[str]
    reasons: list[str] = field(default_factory=list)


def decide(s: Scenario) -> Decision:
    """Cheapest approach that can work first, adding heavier ones only for a stated reason."""
    approaches, reasons = ["prompting"], ["always start with a strong prompt and an eval set"]

    if s.no_suitable_base_model:
        if s.budget_gpu_hours >= 10_000:
            reasons.append("no base model covers the domain and the budget allows a "
                           "pretraining run")
            return Decision(["pretraining"], reasons)
        reasons.append("no suitable base model, but the budget is far too small to pretrain: "
                       "continue pretraining or fine-tune the closest open model instead")
        approaches.append("fine-tuning")

    if s.knowledge_needed:
        fits = s.corpus_tokens <= s.context_tokens // 2
        if fits and not s.knowledge_changes_often and not s.needs_citations:
            reasons.append("the knowledge fits comfortably in the context window: put it in the "
                           "prompt (long-context prompting)")
        else:
            approaches.append("RAG")
            why = []
            if not fits:
                why.append("doesn't fit in the context window")
            if s.knowledge_changes_often:
                why.append("changes often (re-index, don't retrain)")
            if s.needs_citations:
                why.append("needs citations")
            reasons.append("knowledge " + ", ".join(why))

    if s.behaviour_gap or s.latency_or_cost_critical:
        if s.labelled_examples >= 100:
            if "fine-tuning" not in approaches:
                approaches.append("fine-tuning")
            reasons.append("a behaviour/format gap or a cost target, with enough examples to "
                           "fine-tune (e.g. LoRA, Month 5)")
        else:
            reasons.append("fine-tuning would help but needs ~100s of good examples first: "
                           "collect them (few-shot prompting meanwhile)")
    return Decision(approaches, reasons)


SCENARIOS = [
    Scenario("summarise incident tickets in a fixed format", behaviour_gap=True,
             labelled_examples=20),
    Scenario("internal runbook Q&A, docs change weekly", knowledge_needed=True,
             knowledge_changes_often=True, needs_citations=True, corpus_tokens=3_000_000),
    Scenario("answer questions about one 3-page policy", knowledge_needed=True,
             corpus_tokens=2_000, context_tokens=128_000),
    Scenario("classify 50M log lines a day into 12 categories", behaviour_gap=True,
             latency_or_cost_critical=True, labelled_examples=20_000),
    Scenario("support bot over product docs that must answer in the brand's JSON schema",
             knowledge_needed=True, needs_citations=True, corpus_tokens=800_000,
             behaviour_gap=True, labelled_examples=2_000),
    Scenario("LLM for a low-resource language no open model covers", no_suitable_base_model=True,
             budget_gpu_hours=500),
]
