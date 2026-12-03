"""Answer-type constraints for multi-hop QA (pure string rules + one re-ask).

  * yes/no questions ("Are both X and Y ...?") must be answered yes or no;
  * choice questions ("Which film came out first, A or B?") must be answered
    with one of the named options, copied exactly.

`snap` maps an answer onto the allowed set when it already names exactly one
option; otherwise the caller re-asks by scoring each allowed answer as the
continuation of the model's own reasoning (`pick_by_logprob`).
"""
import re
import string

AUX = {"is", "are", "was", "were", "do", "does", "did", "can", "could", "has",
       "have", "had", "will", "would", "should"}


def _norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def choice_options(q):
    q = q.strip().rstrip("?").strip()
    if "," not in q or " or " not in q:
        return None
    tail = q.split(",", 1)[1]
    if " or " not in tail:
        return None
    a, b = tail.rsplit(" or ", 1)
    a, b = a.strip(), b.strip()
    if not a or not b or len(a) > 120 or len(b) > 120:
        return None
    return [a, b]


def allowed(q):
    """List of allowed answers, or None if the question type is open."""
    opts = choice_options(q)
    if opts:
        return opts
    w = q.strip().split()
    if w and w[0].lower() in AUX:
        return ["yes", "no"]
    return None


def snap(answer, opts):
    """Return the option the answer names (exactly one), else None."""
    if not answer:
        return None
    na = _norm(answer)
    if opts == ["yes", "no"]:
        if na in ("yes", "no"):
            return na
        return None
    hits = [o for o in opts if _norm(o) and (_norm(o) == na or _norm(o) in na or na in _norm(o))]
    return hits[0] if len(hits) == 1 else None


def pick_by_logprob(backend, msgs, prefixes, options_list):
    """For each item, the option with the highest mean token logprob after prefix."""
    flat_m, flat_p, flat_c, owner = [], [], [], []
    for i, (m, p, opts) in enumerate(zip(msgs, prefixes, options_list)):
        for o in opts:
            flat_m.append(m); flat_p.append(p); flat_c.append(o); owner.append(i)
    scores = [{} for _ in msgs]
    for s in range(0, len(flat_m), 16):
        res = backend.continuation_logprob(flat_m[s:s + 16], flat_p[s:s + 16], flat_c[s:s + 16])
        for j, (lp, n) in enumerate(res):
            scores[owner[s + j]][flat_c[s + j]] = lp / max(n, 1)
    return [max(sc, key=sc.get) for sc in scores]
