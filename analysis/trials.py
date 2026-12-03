"""Offline trials behind Table 2: replay SoS-RAG step by step on the exact contexts of the official run.

    python analysis/trials.py --part dev  [--shard i/n]   -> results/trials/{cot,cot_fin,cot_fin_type}
    python analysis/trials.py --part test [--shard i/n]   -> results/trials/{cot_test,cot_test_fin,cot_test_fin_type}

  stage 1  EGS generation, 512 tokens, P(null) after the model's own `FINAL:` (if it wrote one)
  stage 2  traces without `FINAL:` are completed by appending "FINAL:"           (+ Complete truncated traces)
  stage 3  yes/no and A-or-B answers are snapped, else re-scored by log-prob       (+ Answer-form check)
The report criterion (TAU) and span rule are applied afterwards in table2.py.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CONDS, ROOT, SPLIT, load_run  # noqa: E402
from model.answer_type import allowed, pick_by_logprob, snap  # noqa: E402
from model.llm import (FINAL_RE, SYSTEM, TEMPLATE, ChatModel, clean_final,  # noqa: E402
                       final_prefix, format_documents)

ap = argparse.ArgumentParser()
ap.add_argument("--part", choices=["dev", "test"], required=True)
ap.add_argument("--shard", default="0/1")
ap.add_argument("--batch-size", type=int, default=16)
args = ap.parse_args()
si, sn = map(int, args.shard.split("/"))
name = "cot" if args.part == "dev" else "cot_test"
by_id = {d["doc_id"]: d for d in map(json.loads, open(ROOT / "data/corpus.jsonl"))}
ctx = load_run("sos_rag")          # contexts (context_doc_ids) are shared by every system
model = ChatModel(max_new_tokens=512)
tag = f"{si}of{sn}"
dirs = [ROOT / "results/trials" / n for n in (name, name + "_fin", name + "_fin_type")]
for d in dirs:
    d.mkdir(parents=True, exist_ok=True)


def msgs_of(qid):
    r = ctx[cond][qid]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": TEMPLATE.format(
                documents=format_documents([by_id[x] for x in r["context_doc_ids"]]), question=r["question"])}]


for cond in CONDS:
    qids = [q for q in ctx[cond] if SPLIT[q] == args.part][si::sn]
    rows = []
    # stage 1: generate (p_null only where the model wrote FINAL: itself)
    for s in range(0, len(qids), args.batch_size):
        b = qids[s:s + args.batch_size]
        msgs = [msgs_of(q) for q in b]
        texts = model.generate(msgs, 512)
        has = [k for k, t in enumerate(texts) if "FINAL:" in t]
        pn = dict(zip(has, model.p_null([msgs[k] for k in has], [texts[k][:texts[k].find("FINAL:") + 6] + " " for k in has]))) if has else {}
        for k, (q, t) in enumerate(zip(b, texts)):
            fm = FINAL_RE.findall(t)
            a = fm[-1].strip().strip('"').strip() if fm else None
            a = None if a is not None and a.lower() in ("null", "none", "missing", "") else a
            rows.append({"qid": q, "answer": a, "p_null": pn.get(k), "text": t})
        print(f"[{cond}] stage1 {min(s + args.batch_size, len(qids))}/{len(qids)}", file=sys.stderr, flush=True)
    write = lambda d, rs: open(d / f"{cond}.{tag}.jsonl", "w").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs))
    write(dirs[0], rows)
    # stage 2: complete truncated traces
    rows = [dict(r) for r in rows]
    todo = [r for r in rows if "FINAL:" not in r["text"]]
    for s in range(0, len(todo), 16):
        b = todo[s:s + 16]
        msgs = [msgs_of(r["qid"]) for r in b]
        pre = [r["text"].rstrip() + "\n\nFINAL: " for r in b]
        for r, o, p in zip(b, model.generate(msgs, 32, prefixes=pre), model.p_null(msgs, pre)):
            r["answer"], r["p_null"], r["forced_final"] = clean_final(o), p, True
    write(dirs[1], rows)
    # stage 3: answer-form check
    rows = [dict(r) for r in rows]
    todo = []
    for r in rows:
        opts = allowed(ctx[cond][r["qid"]]["question"])
        if opts and r["answer"]:
            s_ = snap(r["answer"], opts)
            if s_ is not None:
                r["answer"] = s_
            else:
                todo.append((r, opts))
    if todo:
        picks = pick_by_logprob(model, [msgs_of(r["qid"]) for r, _ in todo], [final_prefix(r["text"]) for r, _ in todo],
                                [[" " + o for o in opts] for _, opts in todo])
        for (r, _), o in zip(todo, picks):
            r["orig_answer"], r["answer"], r["type_reask"] = r["answer"], o.strip(), True
    write(dirs[2], rows)
    print(f"[{cond}] done ({len(todo)} re-asked)", file=sys.stderr, flush=True)
