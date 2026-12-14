"""
Build the mixed v3 question set: one benchmark per failure cause, so no single fixed action wins everywhere.

    dataset       makes this action right   weak cause labels it gives
    popqa         Serve / Search            ReasoningLoad=0, ContextDependence=0
    ambigqa       Clarify                   Ambiguity = 1 for multi-answer, 0 for single-answer
    musique       Decompose                 ReasoningLoad=1
    2wiki         Decompose                 ReasoningLoad=1
    qrecc         Rewrite                   ContextDependence = (gold rewrite differs from the question)

Output: one JSON row per question in learn_v3's ROW FORMAT, minus what labelling adds (raw signals,
symptoms, outcome, action results):
    {"id", "group", "dataset", "question", "answers", "history", "labels", "extra"}

Ambiguous questions: the user means ONE reading. `answers` holds only that reading's answers (picked with the
seed, stored in extra.intended), so Serve is correct only if it happens to answer what the user meant, and the
simulated user reveals extra.interpretations[intended] when asked. extra.all_answers keeps every reading's answers.

    python build_dataset_v3.py --per-dataset 1600 --out questions_v3.jsonl     # 8,000 questions
    python build_dataset_v3.py --check          # small run + assertions
    python build_dataset_v3.py --per-dataset 300 --seed 1 --exclude questions_v3.jsonl --out questions_fresh.jsonl
                                                # untouched test set: no shared id, group or MuSiQue sub-question
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import urllib.request
import zipfile
from collections import Counter

import pandas as pd

HF = "https://huggingface.co/datasets/{}/resolve/refs%2Fconvert%2Fparquet/{}"
QRECC_ZIP = "https://github.com/apple/ml-qrecc/raw/main/dataset/qrecc_data.zip"


def parquet(repo, path):
    return pd.read_parquet(HF.format(repo, path))


def norm(s):
    return re.sub(r"\W+", " ", str(s).lower()).strip()


def popqa(n, rng):
    df = parquet("akariasai/PopQA", "default/test/0000.parquet")
    for r in df.sample(n=min(n, len(df)), random_state=rng.randint(0, 10**6)).itertuples():
        yield {"id": f"popqa-{r.id}", "group": f"popqa-{r.subj_id}", "question": r.question,
               "answers": json.loads(r.possible_answers), "history": [],
               "labels": {"ReasoningLoad": 0, "ContextDependence": 0},
               "extra": {"s_pop": int(r.s_pop), "subj": r.subj, "gold_title": r.s_wiki_title}}


def ambigqa(n, rng):
    df = parquet("sewon/ambig_qa", "full/validation/0000.parquet")
    for r in df.sample(n=min(n, len(df)), random_state=rng.randint(0, 10**6)).itertuples():
        ann = r.annotations                   # shortcut: first annotator only; AmbigQA dev has up to 3
        extra = {"nq_answer": list(r.nq_answer)}
        if ann["type"][0] == "singleAnswer":
            answers, amb = list(ann["answer"][0]), 0
        else:
            qa = ann["qaPairs"][0]
            interps = [{"question": q, "answers": list(a)} for q, a in zip(qa["question"], qa["answer"])]
            intended = rng.randrange(len(interps))
            answers, amb = interps[intended]["answers"], 1
            extra.update(interpretations=interps, intended=intended,
                         all_answers=sorted({a for i in interps for a in i["answers"]}))
        yield {"id": f"ambigqa-{r.id}", "group": f"ambigqa-{r.id}", "question": r.question, "answers": answers,
               "history": [], "labels": {"Ambiguity": amb, "ContextDependence": 0}, "extra": extra}


def musique(n, rng, split="validation"):
    df = parquet("dgslibisey/MuSiQue", f"default/{split}/0000.parquet")
    df = df[df.answerable]
    for r in df.sample(n=min(n, len(df)), random_state=rng.randint(0, 10**6)).itertuples():
        yield {"id": f"musique-{r.id}", "group": f"musique-{r.id}", "question": r.question,
               "answers": [r.answer, *r.answer_aliases], "history": [],
               "labels": {"ReasoningLoad": 1, "ContextDependence": 0},
               "extra": {"hops": len(r.question_decomposition),
                         "decomposition": [d["question"] for d in r.question_decomposition],
                         "gold_titles": sorted({p["title"] for p in r.paragraphs if p["is_supporting"]})}}


def twowiki(n, rng):
    df = parquet("framolfese/2WikiMultihopQA", "default/validation/0000.parquet")
    for r in df.sample(n=min(n, len(df)), random_state=rng.randint(0, 10**6)).itertuples():
        yield {"id": f"2wiki-{r.id}", "group": f"2wiki-{r.id}", "question": r.question, "answers": [r.answer],
               "history": [], "labels": {"ReasoningLoad": 1, "ContextDependence": 0},
               "extra": {"type": r.type, "gold_titles": sorted(set(r.supporting_facts["title"]))}}


def qrecc(n, rng):
    raw = urllib.request.urlopen(QRECC_ZIP, timeout=120).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        name = next(f for f in z.namelist() if f.endswith("qrecc_test.json"))
        turns = json.load(z.open(name))
    turns = [t for t in turns if t["Answer"].strip()]
    rng.shuffle(turns)
    # 3 of 4 rows are follow-ups (turn > 1), so most need the history; first turns are the negatives
    follow = [t for t in turns if t["Turn_no"] > 1][: n * 3 // 4]
    first = [t for t in turns if t["Turn_no"] == 1][: n - len(follow)]
    for t in follow + first:
        ctx = t["Context"]
        history = [[ctx[i], ctx[i + 1]] for i in range(0, len(ctx) - 1, 2)]
        yield {"id": f"qrecc-{t['Conversation_no']}-{t['Turn_no']}", "group": f"qrecc-{t['Conversation_no']}",
               "question": t["Question"], "answers": [t["Answer"]], "history": history,
               "labels": {"ContextDependence": int(norm(t["Rewrite"]) != norm(t["Question"])), "ReasoningLoad": 0},
               "extra": {"rewrite": t["Rewrite"], "source": t["Conversation_source"]}}


SOURCES = {"popqa": popqa, "ambigqa": ambigqa, "musique": musique, "2wiki": twowiki, "qrecc": qrecc}


def subquestions(qid):
    """MuSiQue ids are built from their sub-question ids: musique-2hop__77601_814677 -> {77601, 814677}."""
    return set(qid.split("__", 1)[1].split("_")) if qid.startswith("musique-") and "__" in qid else set()


def fresh(rows, n, old):
    """Rows sharing nothing with the old question set (id, group, MuSiQue sub-question), in the same mix."""
    ids, groups = {r["id"] for r in old}, {r["group"] for r in old}
    subs = set().union(*(subquestions(r["id"]) for r in old))
    rows = [r for r in rows if r["id"] not in ids and r["group"] not in groups and not subquestions(r["id"]) & subs]
    if rows and rows[0]["dataset"] == "qrecc":       # keep 3 follow-ups : 1 first turn, as qrecc() does
        follow = [r for r in rows if r["history"]][: n * 3 // 4]
        return follow + [r for r in rows if not r["history"]][: n - len(follow)]
    if rows and rows[0]["dataset"] == "musique":     # train is 2-hop heavy: match the old set's hop mix
        hops = Counter(r["extra"]["hops"] for r in old if r["dataset"] == "musique")
        quota = {h: round(n * c / sum(hops.values())) for h, c in hops.items()}
        quota[2] += n - sum(quota.values())
        return [r for h, q in sorted(quota.items()) for r in [r for r in rows if r["extra"]["hops"] == h][:q]]
    return rows[:n]


def build(per_dataset, seed=0, only=None, exclude=()):
    rng = random.Random(seed)
    rows = []
    for name, fn in SOURCES.items():
        if only and name not in only:
            continue
        if exclude and name == "musique":    # validation sub-questions are mostly used up; train shares none with it
            fn = lambda n, rng: musique(n, rng, "train")
        got = [{**r, "dataset": name} for r in fn(10**9 if exclude else per_dataset, rng)]
        if exclude:
            got = fresh(got, per_dataset, exclude)
            assert len(got) == per_dataset, f"{name}: only {len(got)} unused questions left"
        print(f"{name:<8} {len(got):>5} rows, labels: "
              f"{ {k: sum(r['labels'].get(k, 0) for r in got) for k in {k for r in got for k in r['labels']}} }")
        rows += got
    return rows


def check(rows):
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for r in rows:
        assert r["question"].strip() and r["answers"] and all(isinstance(a, str) for a in r["answers"]), r["id"]
        assert all(v in (0, 1) for v in r["labels"].values()), r["id"]
    by = {d: [r for r in rows if r["dataset"] == d] for d in {r["dataset"] for r in rows}}
    if "qrecc" in by:
        assert any(r["history"] for r in by["qrecc"]) and any(r["labels"]["ContextDependence"] for r in by["qrecc"])
    if "ambigqa" in by:
        amb = [r for r in by["ambigqa"] if r["labels"]["Ambiguity"]]
        assert amb and all(r["answers"] == r["extra"]["interpretations"][r["extra"]["intended"]]["answers"]
                           for r in amb), "ambiguous rows must carry the intended reading's answers"
    if "musique" in by:
        assert all(r["extra"]["hops"] >= 2 for r in by["musique"])
    print(f"check passed: {len(rows)} rows from {sorted(by)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-dataset", type=int, default=1600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*", choices=list(SOURCES))
    ap.add_argument("--out", default="questions_v3.jsonl")
    ap.add_argument("--exclude", default="", help="old question file: draw only questions that share nothing with it")
    ap.add_argument("--check", action="store_true", help="20 rows per dataset, run the assertions, write nothing")
    a = ap.parse_args()
    old = [json.loads(l) for l in open(a.exclude, encoding="utf-8")] if a.exclude else ()
    rows = build(20 if a.check else a.per_dataset, a.seed, a.only, old)
    check(rows)
    if not a.check:
        with open(a.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"saved {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
