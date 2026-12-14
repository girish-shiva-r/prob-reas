# Development experiments after the confirmatory test (old 7,920 questions only, CV; fresh set not used)

Both are NEGATIVE: they do not improve decisions, so `main` keeps the confirmed model.

1. **Answer, check, then decide** (`answer_check.py`, `answer_check_dev.txt`). The check compares the answer with the
   closed-book answer and with Serve's answer, and the action is chosen by value of information.
   * Safe goal: router −0.004, logistic −0.005 vs the same model without the check. Neither CI excludes 0.
   * The check mostly repeats ParametricAgreement, which is already a signal. For the router it hurts
     calibration (double counting).
2. **Direct edge GroundedConfidence → Outcome** (code changes on this branch, `direct_edge_dev.txt`, 3 fold seeds).
   * Serve log-loss 0.482 → 0.454 (sharper), but ECE 0.020 → 0.035 (worse calibrated).
   * Accuracy vs best fixed +3.0 → +2.9. Safe goal vs logistic −0.062 → −0.057.
   * Diagnosis: the limit is the naive-Bayes assumption (18 signals assumed independent given the causes) →
     overconfident posteriors. It is not one missing edge.
