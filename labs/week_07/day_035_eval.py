# %% [markdown]
# # Day 35 — Evaluating deep models: slices, robustness, error analysis (week project)
#
#     uv run python labs/week_07/day_035_eval.py
#
# Builds one evaluation report for two models: the CI-failure MLP (tabular) and the FashionMNIST
# CNN (images). Writes labs/week_07/output/day_035_eval_report.md. About 2 minutes on CPU.

# %%
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from labs.week_05.compare import set_threads
from labs.week_05.tabular import make_tabular_data
from labs.week_05.train import MLP, fit, predict_proba, seed_everything
from labs.week_07.eval_tools import (
    bootstrap_ci,
    expected_calibration_error,
    per_class_report,
    perturb_images,
    reliability_table,
    slice_metrics,
    tabular_robustness,
    to_markdown,
    top_confusions,
)
from labs.week_07.vision import CLASSES, SmallCNN, load_fashion, predict_logits, train_classifier

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
set_threads(4)
report: list[str] = ["# Evaluation report: Month 2, Week 7 models\n"]

# %% [markdown]
# ## Model 1 — CI failure MLP

# %%
d = make_tabular_data()
seed_everything(0)
mlp = MLP(d.n_features)
fit(mlp, (d.x_train, d.y_train, d.x_val, d.y_val), epochs=40, patience=6)
p = predict_proba(mlp, d.x_test)
y = d.y_test

auc, lo, hi = bootstrap_ci(roc_auc_score, y, p)
ece = expected_calibration_error(y, p)
print(f"test AUC {auc:.3f}  (95% bootstrap CI {lo:.3f}-{hi:.3f})   ECE {ece:.3f}")
print("\nreliability table:")
rel = reliability_table(y, p)
print(rel.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
report += [
    "## CI failure MLP (test split, time-ordered)\n",
    f"- Overall AUC {auc:.3f} (95% CI {lo:.3f}-{hi:.3f}); expected calibration error {ece:.3f}.\n",
    "### Reliability\n", to_markdown(rel), "",
]

# %%
test_df = d.test_df.reset_index(drop=True).copy()
test_df["time_third"] = pd.qcut(test_df["timestamp"].rank(method="first"), 3, labels=["early", "middle", "late"])
by = ["repo", "language", "runner_os", "branch_type", "time_third"]
sl = slice_metrics(test_df, y, p, by)
flagged = sl[sl.significantly_worse]
print(f"\n{len(sl)} slices evaluated; {len(flagged)} have a 95% CI entirely below the overall AUC {auc:.3f}")
cols = ["slice", "n", "actual_rate", "mean_pred", "auc", "ci_low", "ci_high"]
print("\nfive weakest slices:")
print(sl.head(5)[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print("\ntime drift:")
print(sl[sl.slice.str.startswith("time_third")][cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
report += [
    f"### Slices ({len(sl)} evaluated, {len(flagged)} significantly worse than overall)\n",
    to_markdown(sl[cols]), "",
]

# %%
rob = tabular_robustness(lambda x: predict_proba(mlp, x), d.x_test, y, d.feature_names)
print("\nrobustness:")
print(rob.to_string(index=False, float_format=lambda v: f"{v:+.3f}" if abs(v) < 0.5 else f"{v:.3f}"))
report += ["### Robustness\n", to_markdown(rob), ""]

# %% [markdown]
# ## Model 2 — FashionMNIST CNN

# %%
img = load_fashion()
seed_everything(0)
cnn = SmallCNN()
h = train_classifier(cnn, img, epochs=4)
pred = predict_logits(cnn, img.x_test).argmax(-1).numpy()
truth = img.y_test.numpy()
acc = float((pred == truth).mean())
_, alo, ahi = bootstrap_ci(lambda t, q: float((t == q).mean()), truth, pred)
print(f"\nCNN test accuracy {acc:.3f} (95% CI {alo:.3f}-{ahi:.3f}), trained in {h.seconds:.0f}s")

pc = per_class_report(truth, pred, CLASSES)
print("\nper-class recall (weakest first):")
print(pc.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
conf = top_confusions(truth, pred, CLASSES)
print("\nmost common confusions:")
print(conf.to_string(index=False))

rows = [{"case": "clean", "accuracy": acc}]
for kind, levels in [("noise", (0.25, 0.5, 1.0)), ("brightness", (0.5, 1.0)), ("occlude", (8, 14))]:
    for level in levels:
        xp = perturb_images(img.x_test, kind, level)
        rows.append({"case": f"{kind} {level}", "accuracy": float((predict_logits(cnn, xp).argmax(-1).numpy() == truth).mean())})
rob_img = pd.DataFrame(rows)
print("\nrobustness:")
print(rob_img.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
report += [
    "## FashionMNIST CNN\n",
    f"- Test accuracy {acc:.3f} (95% CI {alo:.3f}-{ahi:.3f}) on 2,000 images.\n",
    "### Per class\n", to_markdown(pc), "", "### Confusions\n", to_markdown(conf), "",
    "### Robustness\n", to_markdown(rob_img), "",
]

# %%
# The five worst-confused test images, so a human can look at them.
with torch.no_grad():
    conf_p = torch.softmax(predict_logits(cnn, img.x_test), dim=-1)
wrong = np.where(pred != truth)[0]
worst = wrong[np.argsort(-conf_p[wrong, pred[wrong]].numpy())[:5]]
print("\nmost confident mistakes (index: true -> predicted, confidence):")
for i in worst:
    print(f"  {i}: {CLASSES[truth[i]]} -> {CLASSES[pred[i]]}  {conf_p[i, pred[i]]:.3f}")

(OUT / "day_035_eval_report.md").write_text("\n".join(report), encoding="utf-8")
print(f"\nreport written to {OUT / 'day_035_eval_report.md'}")
