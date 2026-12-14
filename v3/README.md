# Bayesian Epistemic Routing v3

A decision-theoretic Bayesian network that decides, for each question to a RAG system, whether to
**Serve** (answer now), **Rewrite** (resolve it from the conversation), **Search** (search again, wider),
**Decompose** (multi-hop), **Clarify** (ask the user) or **Abstain**. Its 5 hidden cause nodes, one per fix
(Ambiguity→Clarify, ContextDependence→Rewrite, ReasoningLoad→Decompose, EvidenceGap→Search; ParametricGap decides
whether a retrieval miss matters), act as an interpretable bottleneck between the signals and the decision. How
well they match real causes is measured, not assumed: see "Results" (Ambiguity is not identified).

![network](network_v3.png)

## Files

| File | What it is |
|---|---|
| `ber_v3.py` | The network: 5 causes, 18 pre-answer symptoms (+ AnswerGrounding after the answer), 3 context nodes, outcome, one outcome table per action, utility. Exact inference over the 32 cause combinations, anytime routing (value of measuring the next tier), post-answer check. `python ber_v3.py` runs the sanity scenarios. |
| `learn_v3.py` | Learning: cut-offs, EM with weak cause labels, Dirichlet prior strength by grouped CV, random restarts, one outcome table per action, lambda from a target risk. |
| `build_dataset_v3.py` | Builds `questions_v3.jsonl`: 1,600 each (8,000 questions) of PopQA, AmbigQA, MuSiQue, 2WikiMultihopQA, QReCC with weak cause labels; ambiguous questions carry one intended reading. `--check` runs assertions. |
| `label_v3.py` | Labelling stage 1: retrieval (BM25 over all of Wikipedia, offline: `orionweller/wikipedia-bm25s-model`), the signals, and Serve + Rewrite/Search/Decompose/Clarify on every question. Resumable, time-budgeted. |
| `grade_v3.py` | Labelling stage 2: grades every answer (string match, else a qwen3.5:27b judge), writes `learn_v3` rows, prints P(correct) per dataset × action, the best fixed action and the oracle, and `judge_sample.csv` for a hand check. |
| `kaggle/run_v3.ipynb` | Runs both stages on Kaggle (2×T4); `STAGE = "label"` or `"grade"`, commit mode, continues from the previous output. |
| `eval_v3.py` | Final evaluation on the graded labels (exact: every action's real outcome is known): router vs hand-set vs logistic regression (continuous and discretised inputs) vs guess-the-dataset vs best fixed action vs per-dataset best vs oracle; grouped 5-fold CV over 3 fold seeds, with and without Clarify, cost sensitivity, lambda sweep, calibration, cause AUROC vs single signals, leave-one-dataset-out, group bootstrap CIs. Results in `eval_results.txt` (`eval_results_design1.txt`: the first action design). |
| `recovery_test.py` | Parameter recovery on data from a known "true" network: shows the hand-set numbers do not decide the result once weak labels exist, IF the network's structure is right (the synthetic data comes from the model itself). Results in `recovery_results.txt`. |
| `grading_check.md` | Hand checks of the three grading rules ("I don't know" detector, string match, judge). |
| `signals_v3.py` | Tier-0 (question) and tier-1 (retrieval) signal extractors. |
| `llm_probe_v3.py` | Tier-2/3 signals from the answering LLM via Ollama (P("I don't know") by teacher forcing over the top-20 next tokens, closed-book answer). Entity familiarity was dropped after the smoke test (it ranked an obscure name above "Paris"). |
| `build_title_index.py` | Wikipedia title index for NameCollision. |
| `test_signals_v3.py` | Hand-picked checks; `--models` also checks the real reranker and QA models. |
| `kaggle/smoke_test_qwen35_9b.ipynb` | Kaggle (2×T4) smoke test of Qwen3.5-9B with Ollama (prebuilt, nothing compiled): model fully on GPU, thinking off, probe sanity, throughput, labelling-time estimate. |
| `NODE_SPEC_v3.md`, `make_spec.py`, `plot_v3.py` | Generated node specification and diagram. |

## Decisions

- **Answering LLM:** Qwen3.5-9B through **Ollama** (`qwen3.5:9b`, 4-bit), thinking off, raw prompts.
  The SAME model tag is used for labelling (Kaggle) and the local demo; the notebook records the model digest so
  the local copy can be checked against it (`ollama list`). llama.cpp was dropped: it had to be compiled on Kaggle
  and the CUDA build kept failing. Ollama gives at most 20 alternatives per token, so a P("I don't know") step whose
  true token is outside the top 20 is floored and flagged.
- **Grader:** "I don't know" detector, then string match against the gold answers (PopQA golds include Wikidata
  aliases), then a stronger model (Qwen3.5-27B) as judge; never deployed. Checked by hand: `grading_check.md`.
- **Retrieval:** offline BM25 over all of English Wikipedia (33M passages); "Search" means a new LLM-written query
  over a wider pool (top 50) of the same index, not the live web. The live Wikipedia API was dropped: it
  answered HTTP 429 (too many requests) within 30 calls of a local test, and ~70,000 calls are needed.
- **Datasets:** PopQA, AmbigQA, MuSiQue, 2WikiMultihopQA, QReCC (validation/test splits), one per action.
- **Causes:** a cause is kept only if it has its own fix, a weak label in our data, enough cases, and a signal.
  ContextMismatch was merged into EvidenceGap (same fix); TemporalMismatch and EvidenceConflict were dropped (no
  labels in these datasets). Referent and constraint ambiguity were merged into Ambiguity (same fix, clean label).
- **lambda:** not learned. `choose_lambda` can pick it from a target share of wrong answers among served ones,
  but the evaluation reports fixed values (0, 2.5, and a sweep 1–10) instead, so no number is chosen on test data.
- **Signals measured but not used:** TimeWords (dropped from the network; still in the raw rows). Near-constant
  in this data: AnswerTypePresence ("Absent" in 40 of 7,920 rows) and SupportSpread ("Spread" in 446).

## Validation so far

- Network: 8/9 sanity scenarios route as designed; pgmpy `check_model` passes. The miss ("nothing after two
  searches" picks Search over Abstain by 0.02 utility) is decided by hand-set numbers the data cannot learn.
- Learning (`recovery_test.py`, 8,000 synthetic questions, labels in OUR data's pattern, every action run on
  every question): random and hand-set starts give the same network (distance 0.0001) and agree with the true
  router on 92.5% of decisions (regret 0.003 utility per question); table error falls from 0.113 (hand-set) to
  0.051, action tables from 0.113 to 0.057. Without labels, a random start loses the meaning of the causes.
- Kaggle smoke test (2×T4, Ollama, qwen3.5:9b): model fully on GPU, thinking off, P("I don't know") 0.00004 with a
  helpful passage vs 0.996 with an unrelated one, closed-book 0.00002 (famous) vs 0.20 (obscure); 1.2 s per
  question, about 3.3 GPU-hours for 3,000 questions with every action. EntityFamiliarity failed and was removed.
- Actions, design change (one change, decided from a diagnosis, both versions reported): design 1 let an action
  only CLEAR causes (14 fitted probabilities). On real data it over-predicted Decompose (30% predicted vs 23%
  actual correct), could not represent an action that hurts, and tied the best fixed action. Design 2 gives each
  action its own learned table P(outcome | causes, HistoryCandidates); the old model is its prior and still
  handles second rounds (SearchRounds/ClarifyRounds > 0), which the data does not cover.
- Real data: see "Results" below.
- Tier-0 signals on held-out real questions (old PopQA/HotpotQA/CoQA labels, not used for tuning):
  MultiHopForm flags 57% of HotpotQA bridge and 64% of comparison questions, 0.1% of PopQA single-hop
  questions; FollowUpForm fires on 71% of CoQA follow-ups and never on first turns. These are noisy
  symptoms by design: the network learns P(symptom | cause), including how often they miss.
- Tier-1 signals: logic checked with stand-in models (62/62 checks); real models are checked in the
  Kaggle notebook (`test_signals_v3.py --models`).

## Confirmatory test (1,500 fresh questions, preregistered): CONFIRMED

Declared in `PREREGISTRATION.md` and frozen by hash (`FROZEN.sha256`) before the fresh questions were labelled.
Trained once on the 7,920 old questions and tested once on 1,500 new ones that share no question, group or MuSiQue
sub-question with them. Labelling had 0 errors. Output: `confirm_results.txt`.

| comparison (accuracy goal unless noted) | router minus it | 95% CI | expected (CV) |
|---|---|---|---|
| **H1** all actions, vs best fixed action (Clarify) | **+3.5 points** (34.4% vs 30.9%) | [+2.3, +4.7] | +3.0 |
| **H2** no Clarify, vs best fixed action (Search) | **+1.9 points** (31.1% vs 29.3%) | [+0.3, +3.6] | +2.7 |
| secondary: vs guess the benchmark | +1.9 | [+0.6, +3.4] | +1.4 |
| secondary: vs logistic regression | +0.3 | [−0.8, +1.3] | −0.5 |
| secondary: safe goal, vs always abstain | −0.002 | [−0.034, +0.028] | ≈0 |
| secondary: safe goal, vs logistic regression | −0.081 | [−0.111, −0.052] | −0.06 |

* Both primary hypotheses hold. The cross-validated finding replicates on unseen data, and the post-hoc choice
  of design 2 did not inflate it.
* The router also beats benchmark recognition here, and ties logistic regression on accuracy.
* The safe goal fails as expected: the router is no better than always abstaining, and clearly worse than
  logistic regression. The sharpness limit of the 5-cause bottleneck is real.
* On the fresh grading sample the judge agreed with a hand check on 56/60. All 4 misses were over-strict.
  See `grading_check.md`.

**After confirmation:** two development experiments (an answer check before trusting, and a direct
GroundedConfidence → Outcome edge) did not improve decisions. They are on the `dev-experiments` branch
(`v3/experiments/README.md`). The likely limit is the naive-Bayes assumption: correlated signals are counted
twice, which makes the router overconfident. The code exactly as tested is tag `v3-confirmed`.

## Results (7,920 graded questions, `eval_v3.py`, `eval_results.txt`)

Scored on unseen questions only (grouped 5-fold CV, 3 fold seeds; differences are mean over seeds, CIs are group
bootstrap per seed). **Post hoc:** these are the same questions on which design 2 of the action model was chosen
(one change, see above), so they are not a confirmatory test; a fresh, untouched question set is.

| | correct (accuracy goal) | router minus it, points | CI excludes 0 |
|---|---|---|---|
| **router** | **33.9%** | | |
| best fixed action (always Clarify) | 30.8% | +3.0 (sd 0.1) | 3/3 seeds |
| guess the benchmark, then its best action | 32.5% | +1.4 (sd 0.1) | 3/3 |
| best action per benchmark (told the benchmark) | 33.6% | +0.3 | 0/3 |
| logistic regression, same signals | 34.3% | −0.6 (sd 0.1) | below 0 in 2/3 |
| logistic regression, router's own discretised inputs | 34.2% | −0.5 | below 0 in 2/3 |
| hand-set network (no learning) | 31.1% | +2.6 | 3/3 |
| oracle (best action per question, hindsight) | 43.1% | | |

What this supports:
* The router beats every policy that uses one action or only the benchmark identity: +3.0 points over the best
  fixed action, and +1.4 over "recognise the benchmark, use its best action". So about half of the gain over the
  best fixed action is benchmark recognition. The rest comes from per-question signals.
* **Without Clarify** (its simulated user is an oracle): router 31.4% vs best fixed (Search) 28.7%, +2.7 points,
  and +1.2 over the per-benchmark best (CI above 0 in 3/3 seeds). The gain is not an artefact of the Clarify
  simulation.
* Learning matters: +2.6 points over the same network with hand-set numbers.
* The router is about 0.5 points BELOW logistic regression, and the same holds when the regression sees only the
  router's discretised inputs. The cost is the 5-cause bottleneck, not the cut-offs: interpretability costs about
  half a point of accuracy.

What it does not support:
* **Safe goal** (lambda 2.5 + hand-set costs): the router is no better than always abstaining (+0.00, CIs include
  0), while logistic regression is (+0.06). With costs x0.5 or x0 the picture is the same (router +0.01/+0.03,
  logistic +0.07/+0.08). The router is well calibrated (ECE of P(Wrong | Serve) 0.020 vs 0.014) but not sharp
  (Serve log-loss 0.48 vs 0.38 for logistic regression on the same discretised inputs and 0.30 on continuous ones;
  its 10% "safest" questions still get P(Wrong) 0.012 vs 0.003). Again the bottleneck: every signal reaches the
  outcome only through 5 binary causes.
* **Causes "explain why" only partly.** AUROC of the posterior vs the weak labels on unseen questions, next to the
  single signal each cause was designed around and to "dataset only":
  ContextDependence 0.86 (single signal 0.89, dataset 0.99), ParametricGap 0.80 (0.80, 0.66), EvidenceGap 0.76
  (0.81, 0.63), ReasoningLoad 0.90 (0.82, but its label IS the benchmark), Ambiguity 0.55 (0.53, 0.48). The cause
  nodes summarise their main signal about as well as that signal alone. Ambiguity is not identified: within
  AmbigQA the router picks Clarify for 64.6% of ambiguous and 63.5% of unambiguous questions.
* **New kinds of question** (leave one benchmark out, pooled): router 31.6% vs best fixed 30.8% (+0.8) and the
  hand-set network 31.2%. It loses to best fixed on held-out AmbigQA (50.6 vs 54.1) and QReCC (29.1 vs 33.9).
  The gain mostly does not transfer to an unseen benchmark.
* The action mix overstates Clarify: 73% of the router's Clarify picks have exactly Serve's outcome (on PopQA,
  MuSiQue and 2Wiki the simulated Clarify answer is the Serve answer, and in the accuracy goal it costs nothing).

Grading: hand checks of all three rules in `grading_check.md` (judge 57/60, Wilson 95% CI 86–98%, all misses
over-strict; string match and "I don't know" detector each wrong in about 1 of 3,000–10,000 cases).

## Threats to validity

* **No untouched test set.** Design 2 was chosen after seeing CV results on these questions. Two designs only, so
  the optimism is small but not zero. Fix: the confirmatory test declared in `PREREGISTRATION.md`, with code and 1,500 fresh questions frozen by `FROZEN.sha256`, run once by `confirm_v3.py` (done: confirmed, see above).
* **Weak labels are tied to the benchmarks.** ReasoningLoad is 1 for every MuSiQue/2Wiki question and 0 elsewhere
  (611 2Wiki questions are single-hop in form). Ambiguity is labelled only inside AmbigQA (first annotator).
  ContextDependence is 0 outside QReCC. ParametricGap is missing for QReCC and for ambiguous AmbigQA rows, and it
  comes from the same closed-book prompt as its main signal. The assumed 5% label noise is therefore optimistic.
  Sensitivity (pre-declared, fold seed 0): assuming 15% or 30% label noise instead of 5% changes almost nothing:
  accuracy 33.6% / 33.5% (vs 33.9%), no-Clarify 31.4% / 31.3%, safe goal +0.01 / +0.01, cause AUROCs within 0.01.
* **Clarify is simulated by an oracle user** (the gold intended reading / the gold QReCC rewrite). Real users answer
  less helpfully, and asking costs their patience. The no-Clarify tables are the safer numbers.
* **Synthetic recovery assumes the model is right.** `recovery_test.py` draws data from the network itself, with
  labels missing at random. On real data the EM restart spread is 0.02–0.15 (not 0.0001), and the chosen prior
  strength alpha is 30 in 3 of 5 folds, so the hand-set numbers still carry weight. HistoryCandidates One/Many
  occur only in QReCC, so most of those action-table cells stay close to the prior.
* **Hand-set choices that were not learned:** action costs, lambda, LABEL_NOISE, the alpha grid, the signal list.
  Costs and label noise have sensitivity checks; lambda is shown as a sweep.
* **One answering model and one retriever** (qwen3.5:9b, BM25 over Wikipedia). Half of all answers are "I don't
  know", so results may differ for a model that guesses more.
* **Statistics:** CIs are per fold split and treat the fitted models as fixed. There are many comparisons; the
  per-dataset cells are exploratory. Fold seeds vary the headline difference very little (sd 0.1 point).
* **Groups:** PopQA is grouped by subject and QReCC by conversation. AmbigQA and MuSiQue are grouped by question,
  so questions sharing a sub-question can fall into different folds (impact expected to be small, not measured).

## Run

    pip install numpy scipy scikit-learn pgmpy networkx matplotlib spacy rapidfuzz transformers torch
    python -m spacy download en_core_web_sm
    python ber_v3.py            # network + scenarios
    python test_signals_v3.py   # signal checks
    python recovery_test.py     # ~1 min
    python eval_v3.py "../kaggle output/labels_v3.jsonl"   # ~15 min, CPU only
