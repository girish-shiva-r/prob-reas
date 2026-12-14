"""
Improvement 1 (DEVELOPMENT: cross-validation on the 7,920 old questions only; the fresh 1,500 are spent).
Answer first, check, then decide. Before, the router had to choose "answer or abstain" blind, before any
answer existed. Now, after an action answers, it compares that answer with two references it gets for free:
    * the closed-book answer (already produced as a signal), and
    * Serve's answer (cost 0), for the other actions.
Check = (agrees with closed-book?, agrees with Serve?), each Agree / Disagree / NoRef ("I don't know" or
self) -> 9 states.

New node: Check_a, a child of (Outcome_a, ParametricGap, EvidenceGap). The closed-book answer's quality depends
on ParametricGap, and both references depend on the evidence, so conditioning on those two causes avoids
counting the same information twice. P(Check | action, outcome, PG, EG) is fitted on the training folds with the
learned network's cause posterior as weights, and shrunk toward the action's pooled table (ALPHA_CHECK).

The decision becomes a two-step plan (value of information):
    V(a) = sum_k max( P(Correct, k) - lambda P(Wrong, k), 0 ) - cost(a)
i.e. run a, look at its check k, then answer only if that is still worth it. Abstain = 0.
With lambda = 0 nothing changes (answering never loses), so this targets the SAFE goal.

Fair baseline: logistic+check, one multinomial classifier per action on (outcome, check), with the same rule.

    python answer_check.py "../kaggle output/labels_v3.jsonl" --seeds 0,1,2
"""

from __future__ import annotations

import argparse
import json

import numpy as np

import ber_v3 as B
import eval_v3 as E
import grade_v3 as G
import learn_v3 as L

ACTS = E.ACTS
RUN = ACTS[:-1]                                  # actions that produce an answer
K = 9
ALPHA_CHECK = 10.0                               # shortcut: hand-set shrinkage strength; choose by CV if it matters
PE = 2 * B.Z[:, B.CI["ParametricGap"]] + B.Z[:, B.CI["EvidenceGap"]]      # (32,) cause combo -> 4 cells
GOALS = {f"lambda {lam}": lam for lam in (1.0, 2.5, 5.0)}


def ref_state(ans, ref):
    if ref is None or G.is_idk(ref):
        return 2
    return 0 if G.string_match(ans, [ref]) or G.string_match(ref, [ans]) else 1


def check_table(rows):
    """(n, actions that answer) check state of each answer; -1 where the answer is 'I don't know'."""
    Kx = np.full((len(rows), len(RUN)), -1)
    for i, r in enumerate(rows):
        g = r["graded"]
        for j, a in enumerate(RUN):
            if not G.is_idk(g[a]["answer"]):
                Kx[i, j] = 3 * ref_state(g[a]["answer"], g["closed_book"]["answer"]) + \
                    ref_state(g[a]["answer"], None if a == "Serve" else g["Serve"]["answer"])
    return Kx


def fit_check(P, d_tr, Y_tr, K_tr):
    """(actions, 4 PG/EG cells, [Correct, Wrong], K) MAP of P(Check | action, outcome, PG, EG)."""
    q, _ = L._normalise(L.log_joint(B.Router(P), d_tr))          # causes given everything seen in training
    w = q @ np.eye(4)[PE]                                          # (n, 4)
    T = np.zeros((len(RUN), 4, 2, K))
    for j in range(len(RUN)):
        for oi, o in enumerate((0, 2)):
            m = Y_tr[:, j] == o
            T[j, :, oi, :] = w[m].T @ np.eye(K)[K_tr[m, j]]
    pooled = T.sum(1, keepdims=True) + 1.0
    pooled /= pooled.sum(-1, keepdims=True)
    T = T + ALPHA_CHECK * pooled
    return T / T.sum(-1, keepdims=True)


def router_joint(P, rows, cuts, T):
    """J (n, actions, [Correct, Wrong], K) = P(outcome, check | signals); pA (n, actions) = P('I don't know')."""
    d = L.Data(rows, cuts)
    r = B.Router(P)
    q, _ = L._normalise(L.log_joint(r, d, use_labels=False, use_outcome=False))
    J, pA = np.zeros((d.n, len(RUN), 2, K)), np.zeros((d.n, len(RUN)))
    combos = np.stack([d.ctx[k] for k in B.CONTEXT] + [d.X[B.DIRECT]], 1)
    for combo in np.unique(combos, axis=0):
        m = (combos == combo).all(1)
        ctx = {k: B.CONTEXT[k]["states"][v] for k, v in zip(B.CONTEXT, combo)}
        for j, a in enumerate(RUN):
            TO = r.TO(a, ctx, combo[-1])                           # (32, 3)
            J[m, j] = np.einsum("mz,zo,zok->mok", q[m], TO[:, [0, 2]], T[j][PE])
            pA[m, j] = q[m] @ TO[:, 1]
    return J, pA


def logistic_joint(X_tr, Y_tr, K_tr, X_te):
    """Same J and pA from one multinomial classifier per action on the joint label (outcome, check)."""
    J, pA = np.zeros((len(X_te), len(RUN), 2, K)), np.zeros((len(X_te), len(RUN)))
    for j in range(len(RUN)):
        lab = np.where(Y_tr[:, j] == 1, 2 * K, np.where(Y_tr[:, j] == 0, 0, K) + K_tr[:, j])
        m = E._clf().fit(X_tr, lab)
        p = np.zeros((len(X_te), 2 * K + 1))
        p[:, m.classes_] = m.predict_proba(X_te)
        J[:, j], pA[:, j] = p[:, :2 * K].reshape(-1, 2, K), p[:, 2 * K]
    return J, pA


def decide(J, Y, Kx, lam, use_check):
    """Choose by V(a); realise the utility with the true outcome and check. Returns (choice, utility, answered)."""
    cost = E.costs(1.0)
    u_ans = J[:, :, 0] - lam * J[:, :, 1]                          # (n, actions, K)
    V = np.maximum(u_ans, 0).sum(-1) if use_check else u_ans.sum(-1)
    V = np.concatenate([V - cost[:len(RUN)], np.zeros((len(Y), 1))], 1)
    a = V.argmax(1)
    util, answered = np.zeros(len(Y)), np.zeros(len(Y), bool)
    for i, ai in enumerate(a):
        if ai == len(RUN):
            continue
        y, k = Y[i, ai], Kx[i, ai]
        speak = y != 1 and (not use_check or u_ans[i, ai, k] > 0)
        answered[i] = speak
        util[i] = (1.0 if y == 0 else -lam) * speak - cost[ai]
    return a, util, answered


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("labels")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", default="answer_check_results.txt")
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.labels, encoding="utf-8")]
    Y, Kx = E.outcome_table(rows), check_table(rows)
    assert ((Kx == -1) == (Y[:, :len(RUN)] == 1)).all(), "check must be missing exactly where the answer is IDK"
    groups = np.array([r["group"] for r in rows], dtype=object)
    say = E.Report()
    say(f"Improvement 1, development CV on {len(rows)} old questions (fresh set NOT used). ALPHA_CHECK {ALPHA_CHECK}")
    pols = ["router", "router+check", "logistic", "logistic+check"]
    diffs = {}
    for s in [int(x) for x in a.seeds.split(",")]:
        J = {p: np.zeros((len(rows), len(RUN), 2, K)) for p in ("router", "logistic")}
        for f, (tr, te) in enumerate(L.grouped_folds(groups, a.folds, seed=s), 1):
            print(f"seed {s} fold {f}/{a.folds}", flush=True)
            rtr, rte = [rows[i] for i in tr], [rows[i] for i in te]
            prof = L.learn(rtr, seed=s, verbose=False)
            P, cuts = B.Params.from_json(prof["params"]), prof["cutoffs"]
            T = fit_check(P, L.Data(rtr, cuts), Y[tr], Kx[tr])
            J["router"][te], _ = router_joint(P, rte, cuts, T)
            J["logistic"][te], _ = logistic_joint([E.features(r) for r in rtr], Y[tr], Kx[tr],
                                                  [E.features(r) for r in rte])
        say(f"\n=== fold seed {s}: utility per question (correct / wrong / answered), action costs on")
        for g, lam in GOALS.items():
            res = {}
            for p in pols:
                base = p.split("+")[0]
                ch, u, ans = decide(J[base], Y, Kx, lam, use_check=p.endswith("+check"))
                res[p] = u
                y = Y[np.arange(len(Y)), np.minimum(ch, len(RUN) - 1)]
                say(f"   {g:<11} {p:<15} {u.mean():+.3f}   {(ans & (y == 0)).mean():5.1%} / "
                    f"{(ans & (y == 2)).mean():4.1%} / {ans.mean():5.1%}")
            for x, y_ in (("router+check", "router"), ("router+check", "logistic+check"),
                          ("logistic+check", "logistic")):
                d = res[x] - res[y_]
                lo, hi = E.group_bootstrap(d, groups)
                diffs.setdefault((g, x, y_), []).append(d.mean())
                say(f"      {x} - {y_:<15} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        if s == int(a.seeds.split(",")[0]):                  # sanity: no-check router = eval_v3's safe router
            _, u, _ = decide(J["router"], Y, Kx, B.LAMBDA, use_check=False)
            say(f"   (sanity: router without check, lambda {B.LAMBDA}: {u.mean():+.3f}; eval_v3 seed 0 gave +0.002)")
        say("   calibration of P(Wrong | answered, check) for Serve (log-loss, lower = better):")
        for p in ("router", "logistic"):
            m = Y[:, 0] != 1
            pc = J[p][m, 0, :, :][np.arange(m.sum()), :, Kx[m, 0]]       # (answered, 2)
            pw = pc[:, 1] / pc.sum(1)
            yw = (Y[m, 0] == 2).astype(float)
            say(f"      {p:<9} {-np.mean(yw * np.log(pw + 1e-12) + (1 - yw) * np.log(1 - pw + 1e-12)):.4f}"
                f"   ECE {E.ece(pw, yw):.4f}")
    if len(a.seeds.split(",")) > 1:
        say("\n=== across seeds: mean (sd)")
        for k, v in diffs.items():
            say(f"   {k[0]:<11} {k[1]} - {k[2]:<15} {np.mean(v):+.4f} ({np.std(v):.4f})")
    open(a.out, "w").write("\n".join(say.lines) + "\n")


if __name__ == "__main__":
    main()
