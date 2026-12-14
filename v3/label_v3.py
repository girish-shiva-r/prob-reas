"""
Stage 1 of labelling: run the answering LLM on every question, with Serve AND every action, and measure the
signals. Grading is stage 2 (grade_v3.py, a stronger judge model), so nothing here decides "correct".

For each question of questions_v3.jsonl (build_dataset_v3.py):
    retrieval   BM25 over ALL of English Wikipedia (33M ~100-word passages, a fixed offline snapshot:
                orionweller/wikipedia-bm25s-model) -> top 20 -> cross-encoder rerank -> top 3 shown to the LLM
    signals     tier 0 (question), tier 1 (passages), tier 2 (P("I don't know") closed-book and grounded),
                tier 3 input (closed-book answer)
    Serve       answer from those passages
    Rewrite     LLM makes the question stand alone (conversation) -> same retrieval -> answer
    Search      LLM writes a search query -> a WIDER pool (top 50 for that query) -> reranked -> answer
    Decompose   LLM splits into <= 3 sub-questions -> retrieve + answer each -> answer from passages + facts
    Clarify     a SIMULATED user reveals what they meant (AmbigQA: the intended reading; QReCC: the gold
                rewrite; otherwise the user can only repeat the question) -> retrieval -> answer
                (an upper bound on real clarification: the simulated user always answers clearly)
    EvidenceGap weak label: no gold answer string in the 3 passages shown for Serve (not for QReCC, whose
                answers are sentences)

Safe for long Kaggle runs:
    * one JSON line per finished question, flushed immediately; a re-run skips the ids already done
    * --budget-hours: stops starting new questions in time, so the run ends cleanly before Kaggle's limit
    * retrieval is offline (no rate limits, same corpus for every dataset, reproducible); the live Wikipedia API
      was dropped after it refused requests (HTTP 429) within the first 30 calls of a local test
    * the first --check-first questions are checked; the run stops early if too many fail

    python label_v3.py --index-dir /kaggle/tmp/wiki-bm25 --out labels_v3_raw.jsonl --budget-hours 10.5
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

# bm25s imports JAX when installed (Kaggle has it); JAX's first use grabs 75% of GPU memory, starving the
# reranker next to Ollama (seen on Kaggle: CUDA out of memory). Keep JAX on the CPU.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import llm_probe_v3 as P
import signals_v3 as S

INDEX_REPO = "orionweller/wikipedia-bm25s-model"      # bm25s index of all English Wikipedia, Snowball-stemmed


# ============================================================================ offline Wikipedia retrieval
class Wiki:
    """BM25 over a bm25s index directory (memory-mapped: ~33 GB on disk, little RAM). Thread-safe (read-only)."""

    def __init__(self, index_dir):
        import bm25s
        import numpy as np
        import Stemmer
        self.bm25s, self.stemmer = bm25s, Stemmer.Stemmer("english")      # the index was built Snowball-stemmed
        self.bm = bm25s.BM25.load(index_dir, mmap=True, load_corpus=False)
        with open(os.path.join(index_dir, "corpus.mmindex.json")) as f:
            self.offsets = np.array(json.load(f), dtype=np.int64)        # byte offset of each passage
        self.corpus_path = os.path.join(index_dir, "corpus.jsonl")
        self.local = threading.local()                                     # one file handle per thread

    def passage(self, i):
        f = getattr(self.local, "f", None) or open(self.corpus_path, "rb")
        self.local.f = f
        f.seek(int(self.offsets[i]))
        text = json.loads(f.readline())["text"]
        title, _, body = text.partition(" | ")                            # stored as "Title |  body"
        return {"title": title.strip(), "text": f"{title.strip()}: {body.strip()}"}

    def retrieve(self, query, k=20):
        toks = self.bm25s.tokenize(query, stopwords="en", stemmer=self.stemmer, return_ids=False,
                                   show_progress=False)[0]
        toks = [t for t in toks if t in self.bm.vocab_dict]               # unknown words would raise
        if not toks:
            return []
        ids, scores = self.bm.retrieve([toks], k=k, show_progress=False, n_threads=1, backend_selection="numpy")
        return [self.passage(i) for i, sc in zip(ids[0], scores[0]) if sc > 0]


# ============================================================================ grading helpers used here
def norm(s):
    s = re.sub(r"\b(a|an|the)\b", " ", str(s).lower())
    return " ".join(re.sub(r"[^\w\s]", " ", s).split())


def has_gold(passages, answers):
    """Weak EvidenceGap label: does any gold answer occur (whole words) in the passages shown?"""
    text = " " + " ".join(norm(p["text"]) for p in passages) + " "
    return any(f" {norm(a)} " in text for a in answers if norm(a))


# ============================================================================ one question
class Labeller:
    def __init__(self, llms, wiki, nlp, rerank, qa, titles=None):
        self.llms, self.wiki, self.nlp, self.rerank, self.qa, self.titles = llms, wiki, nlp, rerank, qa, titles
        self.model_lock = threading.Lock()          # spaCy / torch models are shared by the worker threads

    def top(self, question, passages, k=3):
        if not passages:
            return []
        with self.model_lock:
            logits = self.rerank(question, [p["text"] for p in passages])
        order = sorted(range(len(passages)), key=lambda i: -float(logits[i]))
        return [passages[i] for i in order[:k]]

    def answer(self, llm, question, passages, history):
        ans, _ = llm.answer(question, [p["text"] for p in passages], history or None)
        return ans

    def run(self, q, i):
        llm = self.llms[i % len(self.llms)]
        t0 = time.time()
        question, hist = q["question"], [tuple(h) for h in q.get("history", [])]
        turns = "\n".join(f"Q: {a}\nA: {b}" for a, b in hist)

        # ---- retrieval + signals (tiers 0-2) ------------------------------------------------
        pool = self.wiki.retrieve(question, 20)
        with self.model_lock:
            t0_sig = S.tier0(self.nlp, question, hist, self.titles)
            t1_sig = S.tier1(self.nlp, question, pool, self.rerank, self.qa, t0_sig["details"]["entities"])
        shown = t1_sig["details"]["ranked"][:3]
        t2 = llm.tier2(question, [p["text"] for p in shown], hist or None)
        row = S.merge(t0_sig, t1_sig, t2)
        cand = row["details"].get("candidate_answers") or []
        agree = P.parametric_agreement(row["details"]["closed_book_answer"], cand[0] if cand else None)
        if agree:
            row["symptoms"]["ParametricAgreement"] = agree
        row["details"].pop("ranked", None)                         # large; titles are kept below

        out = {k: q[k] for k in ("id", "group", "dataset", "question", "answers", "history", "labels", "extra")}
        out.update(symptoms=row["symptoms"], raw=row["raw"], context=row["context"], details=row["details"])
        out["shown_titles"] = [p["title"] for p in shown]
        if q["dataset"] != "qrecc":
            out["evidence_gap"] = not has_gold(shown, q["answers"])

        # ---- Serve and the four actions -----------------------------------------------------
        acts = {"Serve": {"answer": self.answer(llm, question, shown, hist)}}

        rewritten = llm.generate(P.REWRITE_INSTRUCTION.format(turns=turns or "(none)", question=question)) or question
        acts["Rewrite"] = {"query": rewritten,
                           "answer": self.answer(llm, rewritten, self.top(rewritten, self.wiki.retrieve(rewritten)), hist)}

        query = llm.generate(P.QUERY_INSTRUCTION.format(turns=f"Conversation so far:\n{turns}\n\n" if turns else "",
                                                        question=question), n_predict=24) or question
        acts["Search"] = {"query": query,
                          "answer": self.answer(llm, question, self.top(question, self.wiki.retrieve(query, 50)), hist)}

        subs = [s.strip(" -*") for s in llm.generate(P.DECOMPOSE_INSTRUCTION.format(question=question),
                                                     n_predict=96, one_line=False).split("\n") if s.strip(" -*")][:3]
        facts, support, done = [], [], []
        for k, sub in enumerate(subs or [question]):
            for j, a in enumerate(done):
                sub = sub.replace(f"#{j + 1}", a)
            sp = self.top(sub, self.wiki.retrieve(sub), k=2)
            a = self.answer(llm, sub, sp, hist)
            done.append(a)
            facts.append({"title": "fact", "text": f"{sub} {a}"})
            support += sp
        acts["Decompose"] = {"subquestions": subs, "sub_answers": done,
                             "answer": self.answer(llm, question, facts + support[:3], hist)}

        x = q.get("extra", {})
        if "intended" in x:
            clarified = x["interpretations"][x["intended"]]["question"]
        elif q["dataset"] == "qrecc":
            clarified = x["rewrite"]
        else:
            clarified = question                                   # nothing more to reveal
        acts["Clarify"] = {"clarified": clarified,
                           "answer": acts["Serve"]["answer"] if clarified == question else
                           self.answer(llm, clarified, self.top(clarified, self.wiki.retrieve(clarified)), hist)}

        out["actions"] = acts
        out["seconds"] = round(time.time() - t0, 1)
        return out


# ============================================================================ the run
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default="questions_v3.jsonl")
    ap.add_argument("--out", default="labels_v3_raw.jsonl")
    ap.add_argument("--errors", default="label_errors.jsonl")
    ap.add_argument("--index-dir", required=True, help=f"local copy of {INDEX_REPO}")
    ap.add_argument("--servers", default="http://127.0.0.1:11434,http://127.0.0.1:11435")
    ap.add_argument("--model", default=P.MODEL)
    ap.add_argument("--title-index", default="", help="title_index.tsv.gz (NameCollision); omitted -> not measured")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--budget-hours", type=float, default=10.5)
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions (a test run)")
    ap.add_argument("--check-first", type=int, default=40)
    ap.add_argument("--max-error-rate", type=float, default=0.2)
    a = ap.parse_args()
    deadline = time.time() + a.budget_hours * 3600

    qs = [json.loads(l) for l in open(a.questions, encoding="utf-8")]
    random.Random(0).shuffle(qs)        # the file is grouped by dataset: mixed order keeps any stopping point balanced
    if a.limit:
        qs = qs[:a.limit]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out, encoding="utf-8"):
            try:
                done.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass                                            # a half-written last line from a killed run
    todo = [(i, q) for i, q in enumerate(qs) if q["id"] not in done]
    print(f"{len(qs)} questions, {len(done)} already labelled, {len(todo)} to do; "
          f"budget {a.budget_hours} h, {a.workers} workers", flush=True)
    if not todo:
        return

    import spacy
    nlp = spacy.load("en_core_web_sm")
    titles = S.TitleIndex.load(a.title_index) if a.title_index and os.path.exists(a.title_index) else None
    print("NameCollision:", "measured" if titles else "NOT measured (no title index)", flush=True)
    lab = Labeller([P.OllamaLLM(u, a.model) for u in a.servers.split(",")],
                   Wiki(a.index_dir), nlp, S.load_reranker(), S.load_qa(), titles)

    def job(iq):
        try:
            return iq[1]["id"], lab.run(iq[1], iq[0]), None
        except Exception as e:
            return iq[1]["id"], None, f"{type(e).__name__}: {e}\n{traceback.format_exc()[-2000:]}"

    fout, ferr = open(a.out, "a", encoding="utf-8"), open(a.errors, "a", encoding="utf-8")
    ok = err = 0
    t_start, pending, it = time.time(), set(), iter(todo)
    with ThreadPoolExecutor(a.workers) as ex:
        while True:
            while len(pending) < a.workers * 2 and time.time() < deadline:
                nxt = next(it, None)
                if nxt is None:
                    break
                pending.add(ex.submit(job, nxt))
            if not pending:
                break
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for f in finished:
                qid, row, problem = f.result()
                if problem is None:
                    fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    ok += 1
                else:                                   # not written: a re-run retries it
                    err += 1
                    ferr.write(json.dumps({"id": qid, "error": problem}) + "\n")
                    ferr.flush()
                n = ok + err
                if n % 50 == 0 or n == a.check_first:
                    rate = (time.time() - t_start) / max(n, 1)
                    print(f"{n} done ({err} errors), {rate:.1f} s per question, "
                          f"~{rate * (len(todo) - n) / 3600:.1f} h left at this pace", flush=True)
                if n == a.check_first and err / n > a.max_error_rate:
                    for p in pending:
                        p.cancel()
                    raise SystemExit(f"{err}/{n} of the first questions failed: see {a.errors} (first error printed "
                                     f"below)\n" + open(a.errors).readline()[:2000])
    left = len(todo) - ok - err
    print(f"finished: {ok} labelled, {err} errors, {left} not started"
          + (" (time budget reached: run again with this output as input to continue)" if left else ""), flush=True)


if __name__ == "__main__":
    main()
