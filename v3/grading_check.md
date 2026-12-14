# Grading check (7,920 questions × 5 actions = 39,600 graded answers)

Grading (`grade_v3.py`) runs in this order: "I don't know" detector → string match against the gold answers →
qwen3.5:27b judge. Each rule was checked by hand on a sample.

| rule | answers | hand check | result |
|---|---|---|---|
| "I don't know" → Abstain | 20,151 | 40 random + all 7 longer than 20 characters | 40/40 are exactly "I don't know."; of the 7 long ones, 2 contain a partial answer ("October 14 and I don't know.") and are counted as Abstain: 2 in 20,151 |
| string match → Correct | 7,877 | 40 random (20 with a gold of ≤ 3 characters) + all 16 where a gold of ≤ 3 characters matched inside an answer of more than 4 words | 40/40 right. Of the 16 risky ones, about 3 are lenient: the answer is a list of guesses that contains the gold ("England, United States, and California (USA)"). About 3 in 7,877 |
| judge → Correct/Wrong | 11,572 | 60 random (`judge_sample_checked.csv`, two independent checkers) | 57/60 agree (Wilson 95% CI 86–98%). All 3 disagreements are over-strict. By action: Serve 14/15, Rewrite 11/12, Search 11/11, Decompose 11/12, Clarify 10/10, so no action is graded differently (small samples) |

Gold-label noise: about 4/60 sampled judge decisions have a questionable or ambiguous reference (e.g. "The Ring"
screenwriter). This noise is the same for every action, so it lowers all accuracies but does not change their order.

Known weakness: string match accepts a list of guesses that contains the gold. It is rare here (≈ 3 cases), but a
stricter rule (one answer only) would be needed if a model listed answers often.

## Fresh test set (1,500 questions, confirmatory run)

60 random judge decisions checked by hand (`kaggle output/judge_sample_fresh_checked.csv`), BEFORE running
confirm_v3.py: agreement 56/60 (93%).
* All 4 misses were over-strict: #43 ("Shirley Jones and Chorus" names the right people), #3, #22 and #36 (true
  answers to open QReCC questions).
* 3 borderline cases were kept as the gold answer says (genre "visual kei" / "visual novel"; Olmos as producer).

Same pattern as before (57/60, all misses over-strict).
