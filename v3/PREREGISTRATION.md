# Preregistration: confirmatory test of the v3 router

Written 2026-12-13, **before** the fresh questions were labelled or graded. The hashes in `FROZEN.sha256` fix the
code, the question set and this file; `confirm_v3.py` refuses to run if any of them changed.

## Why

Design 2 (one learned outcome table per action) was chosen after seeing cross-validated results on the 7,920 old
questions. Those results (README "Results") are therefore post hoc. This test gives one clean answer.

## Data

* **Training:** all 7,920 graded old questions (`labels_v3.jsonl`), unchanged.
* **Test:** `questions_fresh.jsonl`, 1,500 new questions (300 per benchmark), built with
  `build_dataset_v3.py --per-dataset 300 --seed 1 --exclude questions_v3.jsonl`.
  * No id, group (PopQA subject, QReCC conversation) or MuSiQue sub-question is shared with the old set
    (checked: 0 / 0 / 0).
  * MuSiQue comes from the **train** split, because almost every unused validation question shares a
    sub-question with the old set. The 2/3/4-hop mix matches the old set (53 / 31 / 16%).
  * The other 4 benchmarks use the same splits as before.
* **Labelling and grading:** the same code, models and prompts as the old run (`label_v3.py` with qwen3.5:9b and
  offline BM25; `grade_v3.py` with the qwen3.5:27b judge). Only the notebook's `RUN` switch changes, to "fresh".
* Questions that fail labelling are dropped and the count is reported, as before. If more than 5% fail, that is
  reported as a deviation.

## Analysis (exactly once)

`python confirm_v3.py labels_v3.jsonl labels_fresh.jsonl`

The router and every baseline are trained once on the old questions (seed 0, the same `eval_v3.run_split` as in
cross-validation) and scored on the fresh questions. Differences are utility per question, with 95% CIs from a
group bootstrap over the fresh questions' groups.

**Primary hypotheses.** All must hold; each CI lower bound must be above 0. Requiring every test to pass means no
multiple-comparison correction is needed.

| | goal | actions | router minus | CV estimate |
|---|---|---|---|---|
| H1 | accuracy | all | best fixed action (chosen on training data) | +3.0 points |
| H2 | accuracy | no Clarify | best fixed action | +2.7 points |

**Expected power.**
* The per-question SD of the difference is about 0.25, so the CI half-width with 1,500 questions is about
  ±1.3 points.
* If the true gain is +2 points, each primary test has about 85–90% power.
* A dry run on a split of OLD data (not a result) gave +1.8 [+0.4, +3.3] for H1.

**Secondary (reported, not part of the verdict).**
* Accuracy goal, router vs guess-dataset. Expected +1.4; underpowered.
* Accuracy goal, router vs logistic regression. Expected about −0.5; reported as the cost of interpretability.
* Safe goal, router vs best fixed and vs logistic regression. Expected: no better than always abstaining.
* Per-benchmark accuracy: descriptive only.

## What we will NOT do

* Change the network, the cut-offs, the priors, LABEL_NOISE, the costs, lambda or any baseline after seeing the
  fresh labels.
* Re-run with another seed, or drop questions, to change the verdict.
* Use the fresh questions for any design decision. If a later design is tried, it needs another fresh set.

Whatever the result, it is reported in the README next to the cross-validation numbers.
