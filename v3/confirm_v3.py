"""
The confirmatory test (see PREREGISTRATION.md): train ONCE on all old graded questions, score ONCE on the fresh,
untouched ones. Nothing here is tuned: it reuses eval_v3's policies and metrics unchanged, and refuses to run if
any frozen file differs from FROZEN.sha256 (written when the test was declared, before the fresh labels existed).

    python confirm_v3.py "../kaggle output/labels_v3.jsonl" "../kaggle output/labels_fresh.jsonl"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

import eval_v3 as E

HERE = os.path.dirname(os.path.abspath(__file__))
# (variant, goal, baseline): the pre-declared comparisons. PRIMARY must all hold (each 95% CI above 0).
PRIMARY = [("all actions", "accuracy", "best fixed"), ("no Clarify", "accuracy", "best fixed")]
SECONDARY = [("all actions", "accuracy", "guess-dataset"), ("all actions", "accuracy", "logistic"),
             ("all actions", "safe", "best fixed"), ("all actions", "safe", "logistic")]


def check_frozen(skip=False):
    for line in open(os.path.join(HERE, "FROZEN.sha256")):
        digest, name = line.split()
        now = hashlib.sha256(open(os.path.join(HERE, name), "rb").read()).hexdigest()
        if now != digest:
            if not skip:
                raise SystemExit(f"{name} changed since the preregistration: the test is no longer confirmatory")
            print(f"WARNING (--dry-run): {name} differs from FROZEN.sha256")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train", help="the old graded questions (labels_v3.jsonl)")
    ap.add_argument("test", help="the fresh graded questions (labels_fresh.jsonl)")
    ap.add_argument("--out", default="confirm_results.txt")
    ap.add_argument("--dry-run", action="store_true", help="test the script on a split of OLD data; not a result")
    a = ap.parse_args()
    check_frozen(skip=a.dry_run)

    old = [json.loads(l) for l in open(a.train, encoding="utf-8")]
    new = [json.loads(l) for l in open(a.test, encoding="utf-8")]
    assert not {r["id"] for r in old} & {r["id"] for r in new}, "test questions also in the training file"
    assert not {r["group"] for r in old} & {r["group"] for r in new}, "test groups also in the training file"
    rows = old + new
    Y = E.outcome_table(rows)
    tr, te = np.arange(len(old)), np.arange(len(old), len(rows))
    groups = np.array([r["group"] for r in new], dtype=object)
    say = E.Report()
    say(f"{'DRY RUN on old data - NOT a result. ' if a.dry_run else ''}trained on {len(old)} old questions, "
        f"tested once on {len(new)} fresh ones")
    out, ex = E.run_split(rows, Y, tr, te, seed=0)
    Yte = Y[te]

    for v in E.VARIANTS:
        for g in ("accuracy", "safe"):
            lam, cs = E.GOALS[g]
            E.table(say, f"=== {v.upper()} | {g}", {p: E.summarise(out[(v, g)][p], Yte, lam, cs) for p in E.POLICIES})

    say("\n=== pre-declared comparisons: router minus baseline, utility per question, 95% group-bootstrap CI")
    verdicts = {}
    for kind, tests in (("PRIMARY", PRIMARY), ("secondary", SECONDARY)):
        for v, g, base in tests:
            lam, cs = E.GOALS[g]
            d = E.realised(out[(v, g)]["router"], Yte, lam, cs) - E.realised(out[(v, g)][base], Yte, lam, cs)
            lo, hi = E.group_bootstrap(d, groups)
            verdicts[(kind, v, g, base)] = lo > 0
            say(f"   {kind:<9} {v:<11} {g:<8} vs {base:<13} {d.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  "
                f"{'above 0' if lo > 0 else 'below 0' if hi < 0 else 'includes 0'}")
    ok = all(verdicts[("PRIMARY", *t)] for t in PRIMARY)
    say(f"\nCONFIRMED: the router beats the best fixed action on unseen questions, with and without Clarify"
        if ok else "\nNOT CONFIRMED: at least one primary comparison's CI includes or is below 0")

    ds = np.array([r["dataset"] for r in new])
    say("\nper dataset, accuracy goal (descriptive only):")
    for k in sorted(set(ds)):
        m = ds == k
        say(f"   {k:<8} " + " | ".join(f"{p} {E.summarise(out[('all actions', 'accuracy')][p][m], Yte[m], 0, 0)['accuracy']:.0%}"
                                     for p in ("router", "best fixed", "guess-dataset", "logistic", "oracle")))
    with open(a.out, "w") as f:
        f.write("\n".join(say.lines) + "\n")
    print(f"saved -> {a.out}")


if __name__ == "__main__":
    main()
