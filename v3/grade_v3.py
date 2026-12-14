"""
Stage 2 of labelling: grade every answer of labels_v3_raw.jsonl (label_v3.py) and write learn_v3 rows.

Per answer (Serve, Rewrite, Search, Decompose, Clarify, and the closed-book answer):
    Abstain   the model said it does not know
    Correct   a gold answer occurs in it (whole words), or the JUDGE says it matches a gold answer
    Wrong     otherwise
The judge is a stronger model than the one that answered (default qwen3.5:27b), so no model grades itself.
It sees the question the user MEANT: AmbigQA's intended reading, QReCC's gold rewrite.

Weak labels added here:
    ParametricGap = the closed-book answer is not Correct   (not for QReCC or ambiguous AmbigQA rows, where the
                    bare question cannot show what the model knows)
    EvidenceGap   = label_v3's evidence_gap (no gold string in the passages shown), where it was measured

Outputs:
    labels_v3.jsonl     learn_v3 rows: symptoms, raw, context, labels, outcome (Serve), actions [{name, outcome}]
    judge_sample.csv    60 random judge decisions: check them by hand and report the agreement
    the table of P(correct) per dataset x action, the best single fixed action and the per-question oracle

    python grade_v3.py --raw labels_v3_raw.jsonl --out labels_v3.jsonl --server http://127.0.0.1:11434
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor

import llm_probe_v3 as P

ACTIONS = ["Serve", "Rewrite", "Search", "Decompose", "Clarify"]
JUDGE_INSTRUCTION = (
    "You grade answers to a question against reference answers.\n\nQuestion: {question}\n"
    "Reference answers: {refs}\nModel answer: {answer}\n\n"
    "Does the model answer give the same answer as one of the references (same meaning; extra detail is fine; "
    "a different or missing answer is not)? Reply with Yes or No only."
)


def norm(s):
    s = re.sub(r"\b(a|an|the)\b", " ", str(s).lower())
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def is_idk(answer):
    a = norm(answer)
    return "dont know" in a.replace("don t", "dont") or "do not know" in a or a in ("unknown", "not sure")


def string_match(answer, golds):
    padded = f" {norm(answer)} "
    return any(f" {norm(g)} " in padded for g in golds if norm(g))


def meant_question(row):
    x = row.get("extra", {})
    if "intended" in x:
        return x["interpretations"][x["intended"]]["question"]
    if row["dataset"] == "qrecc":
        return x.get("rewrite") or row["question"]
    return row["question"]


class Grader:
    def __init__(self, judge):
        self.judge = judge

    def grade(self, question, answer, golds):
        """-> (outcome, how): how is 'empty', 'idk', 'match' or 'judge'."""
        if not (answer or "").strip():
            return None, "empty"                     # a generation problem, not a model judgement
        if is_idk(answer):
            return "Abstain", "idk"
        if string_match(answer, golds):
            return "Correct", "match"
        refs = " | ".join(golds[:8])
        reply = self.judge.generate(JUDGE_INSTRUCTION.format(question=question, refs=refs, answer=answer), n_predict=3)
        return ("Correct" if norm(reply).startswith("yes") else "Wrong"), "judge"

    def row(self, r):
        q, golds = meant_question(r), r["answers"]
        graded = {a: dict(zip(("outcome", "how"), self.grade(q, r["actions"][a]["answer"], golds)))
                  for a in ACTIONS}
        cb = r["details"].get("closed_book_answer", "")
        cb_out, cb_how = self.grade(q, cb, golds)
        labels = dict(r["labels"])
        if r["dataset"] != "qrecc" and labels.get("Ambiguity") != 1 and cb_out is not None:
            labels["ParametricGap"] = int(cb_out != "Correct")
        if "evidence_gap" in r:
            labels["EvidenceGap"] = int(r["evidence_gap"])
        return {"id": r["id"], "group": r["group"], "dataset": r["dataset"],
                "symptoms": r["symptoms"], "raw": r["raw"], "context": r["context"], "labels": labels,
                "outcome": graded["Serve"]["outcome"],
                "actions": [{"name": a, "outcome": graded[a]["outcome"]} for a in ACTIONS[1:]
                            if graded[a]["outcome"] is not None],
                "graded": {**{a: {**graded[a], "answer": r["actions"][a]["answer"]} for a in ACTIONS},
                           "closed_book": {"outcome": cb_out, "how": cb_how, "answer": cb}},
                "meant_question": q, "answers": golds}


def summary(rows):
    """P(correct) per dataset x action; the best single fixed action; the per-question oracle."""
    by = {}
    for r in rows:
        by.setdefault(r["dataset"], []).append(r)
    acc = lambda rs, a: sum(r["graded"][a]["outcome"] == "Correct" for r in rs) / max(len(rs), 1)
    print(f"\n{'dataset':<10}{'n':>6}" + "".join(f"{a:>11}" for a in ACTIONS) + f"{'oracle':>9}")
    for d, rs in sorted(by.items()) + [("ALL", rows)]:
        oracle = sum(any(r["graded"][a]["outcome"] == "Correct" for a in ACTIONS) for r in rs) / len(rs)
        print(f"{d:<10}{len(rs):>6}" + "".join(f"{acc(rs, a):>11.1%}" for a in ACTIONS) + f"{oracle:>9.1%}")
    best = max(ACTIONS, key=lambda a: acc(rows, a))
    per_ds_best = {d: max(ACTIONS, key=lambda a: acc(rs, a)) for d, rs in by.items()}
    told = sum(acc(rs, per_ds_best[d]) * len(rs) for d, rs in by.items()) / len(rows)
    print(f"\nbest single fixed action: {best} ({acc(rows, best):.1%})")
    print(f"best action per dataset, if the dataset were known: {told:.1%}  {per_ds_best}")
    print("the router must beat the first number, and should be compared honestly with the second")
    hows = {}
    for r in rows:
        for a in ACTIONS:
            hows[r["graded"][a]["how"]] = hows.get(r["graded"][a]["how"], 0) + 1
    print(f"how answers were graded: {hows}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="labels_v3_raw.jsonl")
    ap.add_argument("--out", default="labels_v3.jsonl")
    ap.add_argument("--server", default="http://127.0.0.1:11434")
    ap.add_argument("--judge", default="qwen3.5:27b")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--sample", default="judge_sample.csv")
    ap.add_argument("--budget-hours", type=float, default=0, help="stop in time (0 = no limit); a re-run continues")
    a = ap.parse_args()
    deadline = time.time() + a.budget_hours * 3600 if a.budget_hours else float("inf")

    raw = [json.loads(l) for l in open(a.raw, encoding="utf-8") if l.strip()]
    done = {}
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            try:
                r = json.loads(l)
                done[r["id"]] = r
            except (ValueError, KeyError):
                pass
    todo = [r for r in raw if r["id"] not in done]
    print(f"{len(raw)} labelled questions, {len(done)} already graded, {len(todo)} to grade", flush=True)
    g = Grader(P.OllamaLLM(a.server, a.judge))
    with open(a.out, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        for start in range(0, len(todo), 200):                  # in blocks, so the time budget is checked
            if time.time() > deadline:
                print(f"time budget reached: {len(todo) - start} questions not graded; run again to continue")
                break
            for row in ex.map(g.row, todo[start:start + 200]):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                done[row["id"]] = row
            print(f"{min(start + 200, len(todo))}/{len(todo)} graded", flush=True)
    rows = list(done.values())
    summary(rows)

    judged = [(r, a) for r in rows for a in ACTIONS if r["graded"][a]["how"] == "judge"]
    random.Random(0).shuffle(judged)
    with open(a.sample, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "action", "question", "gold answers", "model answer", "judge", "your verdict (Correct/Wrong)"])
        for r, act in judged[:60]:
            w.writerow([r["id"], act, r["meant_question"], " | ".join(r["answers"][:5]),
                        r["graded"][act]["answer"], r["graded"][act]["outcome"], ""])
    print(f"\n{a.sample}: {min(60, len(judged))} judge decisions to check by hand")


if __name__ == "__main__":
    main()
