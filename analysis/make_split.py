"""Fixed dev/test split of the 1,000 evaluation questions, stratified by
dataset x task type x answerability. Both conditions of a question land on the
same side. All Phase 2 choices are made on dev; test is touched only to report."""
import json, random
from collections import defaultdict
qs = [json.loads(l) for l in open("data/questions.jsonl")]
buckets = defaultdict(list)
for q in qs:
    buckets[(q["dataset"], q["task_type"], q["answerable"])].append(q["qid"])
rng = random.Random(598)
split = {}
for k in sorted(buckets):
    ids = sorted(buckets[k]); rng.shuffle(ids)
    for j, qid in enumerate(ids):
        split[qid] = "dev" if j % 2 == 0 else "test"
json.dump(split, open("analysis/split.json", "w"), indent=0)
print({s: sum(v == s for v in split.values()) for s in ("dev", "test")})
