"""
Does the learned router beat simple policies? Offline, exact evaluation on the graded labels.
==============================================================================================
Every action was run on every question, so the result of ANY policy is known exactly (no simulation):
a policy picks one action per question and we look up what that action actually produced.

Policies, always scored on questions the router was NOT trained on (grouped 5-fold cross-validation):
  router         the learned Bayesian network (learn_v3.learn on the training folds), max expected utility
  hand-set       the same network with the hand-set numbers (no learning): does learning matter?
  logistic       one logistic regression per action on the same signals (continuous values)
  logistic-disc  the same, but given only the router's own discretised inputs: separates "the 5-cause
                 bottleneck" from "the cut-offs" as the reason a classifier does better
  guess-dataset  a classifier guesses the benchmark from the signals, then uses that benchmark's best
                 action: how much of the router's gain is just recognising the benchmark?
  best fixed     the single action that was best on the training folds, for every question
  per-dataset    the best action per benchmark (training folds). NOT a real policy: it is told the benchmark
  oracle         the best action per question in hindsight: the ceiling

Goals (utility = 1 per correct answer, 0 for "I don't know", -lambda per wrong answer, minus action cost):
  accuracy       lambda 0, no costs
  safe           lambda 2.5 and the network's (hand-set) action costs; also with costs x0.5 and x0, to show
                 how much the hand-set costs decide (sensitivity, not selection)
Robustness: every table again WITHOUT Clarify (its simulated user always answers with the gold reading, an
oracle upper bound); 3 fold seeds (mean +- sd of the key differences); leave-one-dataset-out; cause AUROC
next to the best single signal and to "dataset only"; calibration (ECE) and sharpness (log-loss) of P(Serve).

These analyses were added after an independent review, without changing the router: they measure, they do
not select. --label-noise is a pre-declared sensitivity check of an assumed constant (see README).

    python eval_v3.py "../kaggle output/labels_v3.jsonl" --out eval_results.json        # ~12 min, CPU
"""

from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np

import ber_v3 as B
import learn_v3 as L

ACTS = B.ACTIONS                                     # Serve Rewrite Search Decompose Clarify Abstain
OI = {s: i for i, s in enumerate(B.OUTCOME_STATES)}  # Correct 0, Abstain 1, Wrong 2
GOALS = {"accuracy": (0.0, 0.0), "safe": (B.LAMBDA, 1.0),
         "safe, costs x0.5": (B.LAMBDA, 0.5), "safe, costs x0": (B.LAMBDA, 0.0)}
SWEEP = {f"lambda {lam}": (lam, 1.0) for lam in (1.0, 2.5, 5.0, 10.0)}
VARIANTS = {"all actions": np.ones(len(ACTS), bool),
            "no Clarify": np.array([a != "Clarify" for a in ACTS])}
POLICIES = ["router", "hand-set", "logistic", "logistic-disc", "guess-dataset", "best fixed", "per-dataset",
            "oracle"]
BASELINES = ["best fixed", "guess-dataset", "per-dataset", "logistic", "logistic-disc", "hand-set"]
# best single signal per cause, fixed BEFORE looking at the numbers (the signal the cause was designed around)
SINGLE_SIGNAL = {"Ambiguity": lambda r: r["raw"].get("name_collision_count"),
                 "ContextDependence": lambda r: float(r.get("context", {}).get("HistoryCandidates", "None") != "None"),
                 "ParametricGap": lambda r: r["raw"].get("closed_book_p_idk"),
                 "EvidenceGap": lambda r: r["raw"].get("grounded_p_idk"),
                 "ReasoningLoad": lambda r: float(r["symptoms"].get("MultiHopForm", "Single") != "Single")}


# ----------------------------------------------------------------------------- outcomes and utility
def outcome_table(rows):
    """(n, actions): what each action actually produced. Abstain always produces 'Abstain'."""
    Y = np.full((len(rows), len(ACTS)), OI["Abstain"])
    for i, r in enumerate(rows):
        got = {"Serve": r["outcome"], **{a["name"]: a["outcome"] for a in r["actions"]}}
        for j, a in enumerate(ACTS[:-1]):
            Y[i, j] = OI[got[a]]                    # KeyError = a row without that action: refuse to guess
    return Y


def costs(scale):
    return np.array([B.ACTION_COST[a] * scale for a in ACTS])


def util(lam):
    return np.array([1.0, 0.0, -lam])


# ----------------------------------------------------------------------------- policies' beliefs
def router_probs(P, d):
    """(n, actions, 3) P(outcome | action, signals) from the network, and the cause posterior (n, 32)."""
    r = B.Router(P)
    q, _ = L._normalise(L.log_joint(r, d, use_labels=False, use_outcome=False))
    PO = np.zeros((d.n, len(ACTS), 3))
    combos = np.stack([d.ctx[k] for k in B.CONTEXT] + [d.X[B.DIRECT]], 1)
    for combo in np.unique(combos, axis=0):
        m = (combos == combo).all(1)
        ctx = {k: B.CONTEXT[k]["states"][v] for k, v in zip(B.CONTEXT, combo)}
        assert ctx["ClarifyRounds"] == "0", "extra clarify cost not modelled here"
        for j, a in enumerate(ACTS):
            PO[m, j] = q[m] @ r.TO(a, ctx, combo[-1]) if a != "Abstain" else [0.0, 1.0, 0.0]
    return PO, q


def features(r):
    """The router's inputs as a flat dict for the classifier (categorical one-hot, numeric values)."""
    f = {f"History={r.get('context', {}).get('HistoryCandidates', 'None')}": 1.0}
    for s in B.SYMPTOM_NAMES:
        v = r.get("symptoms", {}).get(s)
        if v is not None:
            f[f"{s}={v}"] = 1.0
    for key, _, _ in L.RAW_SPEC.values():
        v = r.get("raw", {}).get(key)
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            f[key + "_missing"] = 1.0
        elif "p_idk" in key:
            f[key] = math.log10(v + 1e-6)          # probabilities from 1e-5 to 1: log scale
        elif "count" in key:
            f[key] = math.log1p(v)
        else:
            f[key] = float(v)
    return f


def features_disc(r, cuts):
    """Exactly what the router sees: discretised symptoms + history, one-hot."""
    f = {f"History={r.get('context', {}).get('HistoryCandidates', 'None')}": 1.0}
    f.update({f"{s}={v}": 1.0 for s, v in L.discretize(r, cuts).items() if s in B.SYMPTOM_NAMES})
    return f


def _clf():
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(DictVectorizer(sparse=False), StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))


def logistic_probs(Xtr, Y_tr, Xte):
    PO = np.zeros((len(Xte), len(ACTS), 3))
    PO[:, ACTS.index("Abstain")] = [0.0, 1.0, 0.0]
    for j in range(len(ACTS) - 1):
        m = _clf().fit(Xtr, Y_tr[:, j])
        PO[:, j][:, m.classes_] = m.predict_proba(Xte)   # classes absent in training keep probability 0
    return PO


def choose(score, allowed):
    return np.argmax(np.where(allowed, score, -np.inf), 1)


# ----------------------------------------------------------------------------- one train/test split
def run_split(rows, Y, tr, te, seed=0):
    """Train on rows[tr]; return each policy's chosen action on rows[te] for every (variant, goal)."""
    rows_tr, rows_te = [rows[i] for i in tr], [rows[i] for i in te]
    prof = L.learn(rows_tr, seed=seed, verbose=False)
    P, cuts = B.Params.from_json(prof["params"]), prof["cutoffs"]
    PO = {}
    PO["router"], q = router_probs(P, L.Data(rows_te, cuts))
    PO["hand-set"], _ = router_probs(B.handset_params(), L.Data(rows_te, cuts))
    X_tr, X_te = [features(r) for r in rows_tr], [features(r) for r in rows_te]
    PO["logistic"] = logistic_probs(X_tr, Y[tr], X_te)
    PO["logistic-disc"] = logistic_probs([features_disc(r, cuts) for r in rows_tr], Y[tr],
                                         [features_disc(r, cuts) for r in rows_te])
    ds_tr = np.array([r["dataset"] for r in rows_tr])
    ds_te = np.array([r["dataset"] for r in rows_te])
    ds_guess = _clf().fit(X_tr, ds_tr).predict(X_te)
    out = {}
    for v, allowed in VARIANTS.items():
        for g, (lam, cs) in ({**GOALS, **SWEEP} if v == "all actions" else GOALS).items():
            u, c = util(lam), costs(cs)
            U_tr, U_te = u[Y[tr]] - c, u[Y[te]] - c                 # realised utilities
            mean_tr = np.where(allowed, U_tr.mean(0), -np.inf)
            fixed = int(np.argmax(mean_tr))
            per_ds = {k: int(np.argmax(np.where(allowed, U_tr[ds_tr == k].mean(0), -np.inf))) for k in set(ds_tr)}
            ch = {p: choose(PO[p] @ u - c, allowed) for p in ("router", "hand-set", "logistic", "logistic-disc")}
            ch["guess-dataset"] = np.array([per_ds[k] for k in ds_guess])
            ch["best fixed"] = np.full(len(te), fixed)
            ch["per-dataset"] = np.array([per_ds.get(k, fixed) for k in ds_te])
            ch["oracle"] = choose(U_te, allowed)
            out[(v, g)] = ch
    lab_rate = {}                                                  # "dataset only" reference for cause AUROC
    for c in B.CAUSE_NAMES:
        ci = B.CI[c]
        lab = np.array([r["labels"].get(c, -1) for r in rows_tr])
        lab_rate[c] = {k: float(lab[(ds_tr == k) & (lab >= 0)].mean()) if ((ds_tr == k) & (lab >= 0)).any()
                       else np.nan for k in set(ds_tr) | set(ds_te)}
    extra = {"PO": PO, "q": q, "labels": L.Data(rows_te, cuts).L, "ds_guess": ds_guess,
             "ds_rate": {c: np.array([lab_rate[c].get(k, np.nan) for k in ds_te]) for c in B.CAUSE_NAMES},
             "alpha": prof["alpha"], "spread": prof["restarts"]["max_distance_between_starts"]}
    return out, extra


# ----------------------------------------------------------------------------- metrics
def summarise(choice, Y, lam, cs):
    """choice: (n,) action index per question -> utility, accuracy, wrong rate, answered share, action mix."""
    y = Y[np.arange(len(choice)), choice]
    u = util(lam)[y] - costs(cs)[choice]
    return {"utility": float(u.mean()), "accuracy": float((y == 0).mean()), "wrong": float((y == 2).mean()),
            "answered": float((y != 1).mean()),
            "mix": {ACTS[j]: float((choice == j).mean()) for j in range(len(ACTS)) if (choice == j).any()}}


def realised(choice, Y, lam, cs):
    return util(lam)[Y[np.arange(len(choice)), choice]] - costs(cs)[choice]


def group_bootstrap(diff, groups, n=2000, seed=0):
    """95% interval of mean(diff), resampling whole groups (questions about one entity/conversation)."""
    _, g = np.unique(groups, return_inverse=True)
    sums, cnt = np.bincount(g, diff), np.bincount(g)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(sums), np.full(len(sums), 1 / len(sums)), size=n)
    est = (w @ sums) / (w @ cnt)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def auroc(score, y):
    from sklearn.metrics import roc_auc_score
    ok = ~np.isnan(score)
    return float(roc_auc_score(y[ok], score[ok])) if len(set(y[ok])) == 2 else float("nan")


def logloss(p, y):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())


def ece(p, y, bins=10):
    """Expected calibration error of a probability p for a 0/1 event y (equal-count bins)."""
    order = np.argsort(p)
    return float(sum(abs(p[b].mean() - y[b].mean()) * len(b) for b in np.array_split(order, bins)) / len(p))


# ----------------------------------------------------------------------------- report
class Report:
    def __init__(self):
        self.lines = []

    def __call__(self, s=""):
        print(s, flush=True)
        self.lines.append(s)


def table(say, title, results):
    say(f"\n{title}")
    say(f"   {'policy':<15}{'utility':>9}{'correct':>9}{'wrong':>8}{'answered':>10}   actions chosen")
    for p, m in results.items():
        mix = ", ".join(f"{a} {v:.0%}" for a, v in sorted(m["mix"].items(), key=lambda x: -x[1]) if v >= 0.01)
        say(f"   {p:<15}{m['utility']:>9.3f}{m['accuracy']:>9.1%}{m['wrong']:>8.1%}{m['answered']:>10.1%}   {mix}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", default="0,1,2", help="fold seeds; full tables for the first, key differences for all")
    ap.add_argument("--label-noise", type=float, default=None, help="sensitivity check of learn_v3.LABEL_NOISE")
    ap.add_argument("--out", default="eval_results.json")
    ap.add_argument("--no-lodo", action="store_true", help="skip leave-one-dataset-out (5 more trainings)")
    a = ap.parse_args()
    if a.label_noise is not None:
        L.LABEL_NOISE = a.label_noise
    seeds = [int(s) for s in a.seeds.split(",")]

    rows = [json.loads(l) for l in open(a.labels, encoding="utf-8")]
    Y = outcome_table(rows)
    ds = np.array([r["dataset"] for r in rows])
    groups = np.array([r.get("group", r["id"]) for r in rows], dtype=object)
    say = Report()
    say(f"{len(rows)} graded questions, {len(set(ds))} datasets; every action's real outcome is known for each; "
        f"label noise assumed {L.LABEL_NOISE}")
    n_serve = sum(r["outcome"] == "Correct" for r in rows)
    n_search = sum(x["name"] == "Search" and x["outcome"] == "Correct" for r in rows for x in r["actions"])
    assert (Y[:, 0] == 0).sum() == n_serve and (Y[:, ACTS.index("Search")] == 0).sum() == n_search

    # ---------------------------------------------------------------- cross-validation, every seed
    per_seed = []
    for s in seeds:
        choice, PO, Q, ds_rate = {}, {}, np.zeros((len(rows), len(B.Z))), {}
        labels = np.full((len(rows), len(B.CAUSE_NAMES)), -1)
        guess, info = np.empty(len(rows), dtype=object), []
        for k, (tr, te) in enumerate(L.grouped_folds(groups, a.folds, seed=s), 1):
            print(f"seed {s} fold {k}/{a.folds}: training on {len(tr)}, testing on {len(te)} unseen questions ...",
                  flush=True)
            out, ex = run_split(rows, Y, tr, te, seed=s)
            for key, ch in out.items():
                for p, v in ch.items():
                    choice.setdefault(key, {}).setdefault(p, np.zeros(len(rows), int))[te] = v
            for p, v in ex["PO"].items():
                PO.setdefault(p, np.zeros((len(rows), len(ACTS), 3)))[te] = v
            labels[te] = ex["labels"]
            Q[te], guess[te] = ex["q"], ex["ds_guess"]
            for c, v in ex["ds_rate"].items():
                ds_rate.setdefault(c, np.full(len(rows), np.nan))[te] = v
            info.append((ex["alpha"], ex["spread"]))
        per_seed.append({"seed": s, "choice": choice, "PO": PO, "Q": Q, "labels": labels, "ds_rate": ds_rate,
                         "guess": guess, "info": info})

    res = {"seeds": seeds}
    S0 = per_seed[0]
    say(f"\nfold seed {seeds[0]} in full (other seeds: key differences at the end)")
    say(f"   prior strength alpha per fold: {[i[0] for i in S0['info']]}; EM restart spread (real data): "
        f"{[round(i[1], 3) for i in S0['info']]}")
    say(f"   guess-dataset classifier names the right benchmark for {np.mean(S0['guess'] == ds):.0%} of questions")

    # ---------------------------------------------------------------- 1. main tables (first seed)
    fixed_all = {f"always {x}": np.full(len(rows), j) for j, x in enumerate(ACTS)}
    for v in VARIANTS:
        for g in ("accuracy", "safe"):
            lam, cs = GOALS[g]
            r_ = {p: summarise(S0["choice"][(v, g)][p], Y, lam, cs) for p in POLICIES}
            if v == "all actions":
                r_.update({k: summarise(ch, Y, lam, cs) for k, ch in fixed_all.items()})
            res[f"{v} | {g}"] = r_
            what = ("most correct answers (lambda 0, no costs)" if g == "accuracy" else
                    f"safe (lambda {lam}, action costs {B.ACTION_COST}): a wrong answer costs {lam} correct ones")
            table(say, f"=== {v.upper()} | {what}", r_)
            assert r_["oracle"]["utility"] >= max(m["utility"] for m in r_.values()) - 1e-9
            for other in BASELINES:
                d_ = realised(S0["choice"][(v, g)]["router"], Y, lam, cs) - \
                    realised(S0["choice"][(v, g)][other], Y, lam, cs)
                lo, hi = group_bootstrap(d_, groups)
                verdict = "router better" if lo > 0 else "router worse" if hi < 0 else "no clear difference"
                say(f"   router - {other:<14} {d_.mean():+.3f} per question, 95% CI [{lo:+.3f}, {hi:+.3f}]  {verdict}")
            if v == "all actions":
                say("   per dataset, utility (correct) - exploratory, not corrected for multiple comparisons:")
                for k in sorted(set(ds)):
                    m = ds == k
                    say(f"      {k:<8} " + " | ".join(
                        f"{p} {summarise(S0['choice'][(v, g)][p][m], Y[m], lam, cs)['utility']:+.3f} "
                        f"({summarise(S0['choice'][(v, g)][p][m], Y[m], lam, cs)['accuracy']:.0%})"
                        for p in ("router", "logistic", "guess-dataset", "best fixed", "per-dataset", "oracle")))

    # ---------------------------------------------------------------- 2. cost sensitivity and lambda sweep
    say("\n=== how much do the hand-set action costs decide the safe goal? (lambda 2.5; sensitivity, not selection)")
    for g in ("safe", "safe, costs x0.5", "safe, costs x0"):
        lam, cs = GOALS[g]
        r_ = {p: summarise(S0["choice"][("all actions", g)][p], Y, lam, cs)
              for p in ("router", "logistic", "best fixed", "oracle")}
        res[f"cost sensitivity | {g}"] = r_
        say(f"   costs x{cs:<4}" + " | ".join(f"{p} {m['utility']:+.3f} (correct {m['accuracy']:.0%}, "
                                             f"wrong {m['wrong']:.1%})" for p, m in r_.items()))
    say("\n=== the router trading answers for safety (action costs on)")
    say(f"   {'lambda':>7} | {'router: correct/wrong/answered':>32} | {'best fixed':>26} | {'logistic':>26}")
    for g, (lam, cs) in SWEEP.items():
        row = {p: summarise(S0["choice"][("all actions", g)][p], Y, lam, cs) for p in ("router", "best fixed", "logistic")}
        res[f"sweep | {g}"] = row
        f = lambda m: f"{m['accuracy']:.1%}/{m['wrong']:.1%}/{m['answered']:.0%} u{m['utility']:+.3f}"
        say(f"   {lam:>7} | {f(row['router']):>32} | {f(row['best fixed']):>26} | {f(row['logistic']):>26}")

    # ---------------------------------------------------------------- 3. beliefs: calibration, sharpness, causes
    say("\n=== P(outcome of Serve) on unseen questions: calibration (ECE of P(Wrong), lower = better calibrated) "
        "and sharpness (log-loss)")
    for p in ("router", "hand-set", "logistic-disc", "logistic"):
        pw = S0["PO"][p][:, 0, 2]
        say(f"   {p:<14} log-loss {logloss(S0['PO'][p][:, 0], Y[:, 0]):.4f}   ECE {ece(pw, (Y[:, 0] == 2).astype(float)):.4f}"
            f"   P(Wrong) range of the 10% safest / riskiest: {np.quantile(pw, 0.1):.3f} / {np.quantile(pw, 0.9):.3f}")
    say("   (logistic-disc sees only the router's discretised inputs: router vs logistic-disc = cost of the 5-cause "
        "bottleneck; logistic-disc vs logistic = cost of the cut-offs)")
    say("\n=== does the posterior find each weak cause label? AUROC on unseen questions (0.5 = chance)")
    say(f"   {'cause':<18}{'posterior':>10}{'best single signal':>20}{'dataset only':>14}   (single signal used)")
    res["cause_auroc"] = {}
    sig_name = {"Ambiguity": "name_collision_count", "ContextDependence": "HistoryCandidates != None",
                "ParametricGap": "closed_book_p_idk", "EvidenceGap": "grounded_p_idk",
                "ReasoningLoad": "MultiHopForm != Single"}
    for c in B.CAUSE_NAMES:
        ci = B.CI[c]
        m = S0["labels"][:, ci] >= 0
        if not m.any():
            continue
        y = S0["labels"][m, ci]
        post = (S0["Q"] @ B.Z[:, ci])[m]
        single = np.array([np.nan if (v := SINGLE_SIGNAL[c](rows[i])) is None else float(v)
                           for i in np.where(m)[0]])
        row = {"posterior": auroc(post, y), "single": auroc(single, y), "dataset_only": auroc(S0["ds_rate"][c][m], y)}
        within = [auroc(post[ds[m] == k], y[ds[m] == k]) for k in sorted(set(ds[m]))]
        row["posterior_within_dataset"] = float(np.nanmean(within)) if not all(map(math.isnan, within)) else None
        res["cause_auroc"][c] = row
        say(f"   {c:<18}{row['posterior']:>10.2f}{row['single']:>20.2f}{row['dataset_only']:>14.2f}   ({sig_name[c]})")
    amb = (ds == "ambigqa") & (S0["labels"][:, B.CI["Ambiguity"]] >= 0)
    ch = S0["choice"][("all actions", "accuracy")]["router"]
    for y_ in (1, 0):
        mm = amb & (S0["labels"][:, B.CI["Ambiguity"]] == y_)
        say(f"   AmbigQA, Ambiguity label {y_}: router picks Clarify for {np.mean(ch[mm] == ACTS.index('Clarify')):.1%}")
    same = (ch == ACTS.index("Clarify")) & (Y[:, ACTS.index("Clarify")] == Y[:, 0])
    say(f"   of the router's Clarify picks, {same.sum() / max((ch == ACTS.index('Clarify')).sum(), 1):.0%} have exactly "
        f"Serve's outcome (on PopQA/MuSiQue/2Wiki the simulated Clarify answer IS the Serve answer)")

    # ---------------------------------------------------------------- 4. key differences across fold seeds
    say(f"\n=== key differences across fold seeds {seeds}: router minus baseline, utility per question "
        f"(accuracy goal: x100 = points of accuracy)")
    res["across_seeds"] = {}
    for v in VARIANTS:
        for g in ("accuracy", "safe"):
            lam, cs = GOALS[g]
            for other in BASELINES:
                ds_ = [float((realised(S["choice"][(v, g)]["router"], Y, lam, cs)
                              - realised(S["choice"][(v, g)][other], Y, lam, cs)).mean()) for S in per_seed]
                cis = [group_bootstrap(realised(S["choice"][(v, g)]["router"], Y, lam, cs)
                                       - realised(S["choice"][(v, g)][other], Y, lam, cs), groups) for S in per_seed]
                n_pos = sum(lo > 0 for lo, _ in cis)
                n_neg = sum(hi < 0 for _, hi in cis)
                res["across_seeds"][f"{v} | {g} | {other}"] = {"diffs": ds_, "cis": cis}
                say(f"   {v:<12} {g:<9} vs {other:<14} mean {np.mean(ds_):+.4f}  sd {np.std(ds_):.4f}   "
                    f"CI above 0 in {n_pos}/{len(seeds)} seeds, below 0 in {n_neg}/{len(seeds)}")

    # ---------------------------------------------------------------- 5. leave one dataset out
    if not a.no_lodo:
        say("\n=== leave one dataset out: train on 4 benchmarks, test on the 5th (a new kind of question)")
        res["lodo"] = {}
        pooled = {g: {} for g in ("accuracy", "safe")}
        lodo_pol = ("router", "hand-set", "logistic", "guess-dataset", "best fixed", "oracle")
        for k in sorted(set(ds)):
            tr, te = np.where(ds != k)[0], np.where(ds == k)[0]
            out, _ = run_split(rows, Y, tr, te, seed=seeds[0])
            res["lodo"][k] = {}
            for g in ("accuracy", "safe"):
                lam, cs = GOALS[g]
                r_ = {p: summarise(out[("all actions", g)][p], Y[te], lam, cs) for p in lodo_pol}
                for p in lodo_pol:
                    pooled[g].setdefault(p, np.zeros(len(rows), int))[te] = out[("all actions", g)][p]
                res["lodo"][k][g] = r_
                say(f"   {k:<8} {g:<9} " + " | ".join(f"{p} {m['utility']:+.3f} ({m['accuracy']:.0%})"
                                                     for p, m in r_.items()))
        for g in ("accuracy", "safe"):
            lam, cs = GOALS[g]
            r_ = {p: summarise(ch, Y, lam, cs) for p, ch in pooled[g].items()}
            res["lodo"][f"pooled | {g}"] = r_
            say(f"   POOLED   {g:<9} " + " | ".join(f"{p} {m['utility']:+.3f} ({m['accuracy']:.1%})"
                                                  for p, m in r_.items()))

    say("\nNotes: Clarify's simulated user always answers with the gold reading (an oracle upper bound): see the "
        "'NO CLARIFY' tables. 'per-dataset' is told the benchmark, which a real system is not. These results were "
        "seen while choosing design 2 of the action model (post hoc); a fresh, untouched test set is the "
        "confirmatory check.")
    json.dump({"results": res, "report": say.lines}, open(a.out, "w"), indent=1, default=float)
    open(a.out.replace(".json", ".txt"), "w").write("\n".join(say.lines) + "\n")
    print(f"\nsaved -> {a.out} and {a.out.replace('.json', '.txt')}")


if __name__ == "__main__":
    sys.exit(main())
