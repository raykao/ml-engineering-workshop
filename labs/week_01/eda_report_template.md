# EDA report: <dataset name>

> **Author:** <you> · **Date:** <date> · **Data version:** <file name, row count, commit SHA>
> **Code:** <link to the notebook/script in your ml-lab repo that produced every number below>

Write for a colleague who will build the model next week. Every claim needs a number, and every
number needs to come from code you can rerun. Aim for 1–2 pages plus figures.

## 1. Question and context

- What are we trying to predict, for whom, and **at what moment** (what is known at that time)?
- What would a useful model change in practice (for example, which runs get extra scrutiny)?

## 2. Data overview

- Rows, columns, time range, what one row represents.
- Column groups: identifiers, categorical features, numeric features, target, anything else.
- Dtype fixes you made (categoricals, datetimes) and why.

## 3. Target and class balance

- Class counts and shares. What accuracy does "always predict the majority class" get?
- Why that makes accuracy a misleading headline metric here.

## 4. Data quality

- Missing values: which columns, how many, and whether missingness relates to the target.
- Impossible or surprising values (negative counts, outliers, duplicates).

## 5. Distributions and transformations

- Which numeric columns are skewed? Skewness before and after `log1p`.
- One histogram that makes the point.

## 6. Relationships with the target

- Failure rate by the most informative categorical columns (with run counts, so small groups
  are visible).
- Any time-of-day or day-of-week pattern.
- Correlations with the target, and one thing correlation misses here.

## 7. Suspicious findings and risks

- Any feature that separates the classes "too well". Would it be known at prediction time?
- Anything else that could make an offline evaluation look better than reality.

## 8. Hypotheses and next steps

- 3–5 hypotheses to test when modelling (for example, "dependency-update runs fail more often
  regardless of change size").
- What you would ask the data owner.

## Appendix: figures

List each saved figure with a one-line caption.
