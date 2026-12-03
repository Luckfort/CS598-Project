"""
SoS-RAG (Search-or-Stop RAG) = Evidence-Guided Search (EGS) + Answer Reporting Control (ARC).

`run.py` imports `build_messages`, `get_model` and `parse_output` from this file.
Frozen Qwen3-4B-Instruct-2507, greedy decoding, the course retriever; only prompts
and model calls differ from the baseline.

EGS  The model resolves one sub-question per hop from the retrieved documents,
     cites the document, and writes "missing" + `FINAL: null` when a required hop
     has no support. Otherwise it ends with `FINAL: <shortest answer span>`.
ARC  (a) Whether to report. If the 512-token budget expires before `FINAL:`,
         append "FINAL:" to the partial trace and let the model write a candidate;
         report it only if P(next token = null) < TAU, else abstain.
     (b) How to report. yes/no and "A or B" questions must get an allowed answer
         (`answer_type.py`); where-questions: "City, Country" -> "City".
"""
import json
import re
from typing import Any, Dict, List, Sequence

from model.answer_type import allowed, pick_by_logprob, snap

COT_TOKENS = 512     # EGS generation budget
FINISH_TOKENS = 32   # tokens for the forced `FINAL:` completion
TAU = 0.03           # ARC report criterion on P(null); selected on the dev split

SYSTEM = "You answer multi-hop questions using only the provided documents."
TEMPLATE = """Documents:
{documents}

Question: {question}

Work step by step.
1. Break the question into the simple sub-questions it is made of, in order.
2. Answer each sub-question using the documents, citing the document number, and use each answer in the next sub-question.
3. If a sub-question cannot be answered from the documents, write "missing" for it and stop.

Then give the final answer to the ORIGINAL question as the shortest span that answers it (a name, place, date, number, title, or yes/no), copied as written in the documents.
End with exactly one line:
FINAL: <answer>
or, if any needed step is missing from the documents:
FINAL: null"""
NO_CONTEXT = "Question: {question}\n\nGive a short answer. End with exactly one line:\nFINAL: <answer>"

FINAL_RE = re.compile(r"FINAL:\s*(.*)", re.I)
WHERE_RE = re.compile(r"^(where|in which (city|country|place))|place of", re.I)
NULLISH = {"null", "none", "missing", "unknown", "n/a", "na", ""}


def format_documents(chunks: Sequence[dict]) -> str:
    if not chunks:
        return "(none)"
    return "\n\n".join(f"[{i}] {c.get('title') or ''}".rstrip() + f"\n{c['text']}"
                       for i, c in enumerate(chunks, start=1))


class PromptBundle(list):
    """Chat messages that also carry the question; `run.py` passes it through unchanged."""

    def __init__(self, messages, question, chunks):
        super().__init__(messages)
        self.question, self.chunks = question, list(chunks)


def build_messages(question: str, chunks: Sequence[dict]) -> PromptBundle:
    user = (TEMPLATE.format(documents=format_documents(chunks), question=question)
            if chunks else NO_CONTEXT.format(question=question))
    return PromptBundle([{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": user}], question, chunks)


def parse_output(raw: str, n_chunks: int) -> Dict[str, Any]:
    """`generate` returns one JSON object per question: {"answer": str|null, ...}."""
    try:
        ans = json.loads(raw).get("answer")
    except (json.JSONDecodeError, AttributeError):
        return {"answer": None, "cited": [], "parse_ok": False}
    if isinstance(ans, str):
        ans = ans.strip().strip('"').strip()
        ans = None if ans.lower() in NULLISH else ans
    return {"answer": ans or None, "cited": [], "parse_ok": True}


def clean_final(text: str | None) -> str | None:
    """First line of a `FINAL:` completion, without quotes / trailing period."""
    if text is None:
        return None
    a = text.strip().split("\n")[0].strip().strip('"').strip().rstrip(".").strip()
    return None if a.lower() in NULLISH else a


def final_prefix(trace: str) -> str:
    """The model's own reasoning, ending right after its (possibly appended) `FINAL:`."""
    i = trace.rfind("FINAL:")
    return trace[:i + 6] if i >= 0 else trace.rstrip() + "\n\nFINAL:"


class ChatModel:
    """Qwen chat model with the three calls SoS-RAG needs: greedy generation
    (optionally continuing a forced prefix), P(null) at the next token, and the
    log-probability of a continuation."""

    def __init__(self, model_name="Qwen/Qwen3-4B-Instruct-2507", device="auto",
                 max_new_tokens=128, dtype="float16", max_input_tokens=8192, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers import __version__ as tf_version

        self.name, self.max_new_tokens, self.max_input_tokens = model_name, max_new_tokens, max_input_tokens
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        key = "dtype" if tuple(int(x) for x in tf_version.split(".")[:2]) >= (4, 56) else "torch_dtype"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, device_map=device, **{key: getattr(torch, dtype) if dtype != "auto" else "auto"})
        self.model.eval()
        self.pad_id = self.tok.pad_token_id or self.tok.eos_token_id
        # every vocabulary token that spells "null" (with or without a leading space)
        self.null_ids = torch.tensor([i for i in range(len(self.tok))
                                      if self.tok.decode([i]).strip().startswith("null")])

    def _prompt(self, messages, prefix=""):
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefix

    def _enc(self, texts):
        return self.tok(texts, return_tensors="pt", padding=True, padding_side="left", truncation=True,
                        max_length=self.max_input_tokens, add_special_tokens=False).to(self.model.device)

    def generate(self, batch, max_new_tokens=None, prefixes=None) -> List[str]:
        prefixes = prefixes or [""] * len(batch)
        enc = self._enc([self._prompt(m, p) for m, p in zip(batch, prefixes)])
        with self.torch.inference_mode():
            out = self.model.generate(**enc, max_new_tokens=max_new_tokens or self.max_new_tokens,
                                      do_sample=False, pad_token_id=self.pad_id)
        return [self.tok.decode(g, skip_special_tokens=True) for g in out[:, enc["input_ids"].shape[1]:]]

    def p_null(self, batch, prefixes) -> List[float]:
        """Probability that the next token after `prefix` is `null`."""
        enc = self._enc([self._prompt(m, p) for m, p in zip(batch, prefixes)])
        with self.torch.inference_mode():
            logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :]
        p = self.torch.softmax(logits.float(), dim=-1)
        return [float(p[b, self.null_ids.to(p.device)].sum()) for b in range(p.shape[0])]

    def continuation_logprob(self, batch, prefixes, conts) -> List[tuple]:
        """(sum log-prob, n tokens) of `cont` after `prefix`, teacher forced."""
        torch = self.torch
        heads = [self._prompt(m, p) for m, p in zip(batch, prefixes)]
        n_cont = [len(self.tok(h + c, add_special_tokens=False)["input_ids"])
                  - len(self.tok(h, add_special_tokens=False)["input_ids"]) for h, c in zip(heads, conts)]
        enc = self._enc([h + c for h, c in zip(heads, conts)])
        keep = max(n_cont) + 1
        with torch.inference_mode():
            logp = torch.log_softmax(self.model(**enc, logits_to_keep=keep).logits.float(), dim=-1)
        ids, out = enc["input_ids"][:, -keep:], []
        for b, n in enumerate(n_cont):
            if n <= 0:
                out.append((0.0, 0))
                continue
            tgt, pred = ids[b, keep - n:], logp[b, keep - n - 1:keep - 1]
            out.append((float(pred.gather(-1, tgt[:, None]).sum()), n))
        return out


class SoSRAG:
    def __init__(self, backend: ChatModel):
        self.b, self.name = backend, backend.name

    def generate(self, batch) -> List[str]:
        bundles, n = list(batch), len(batch)
        # --- EGS: hop-by-hop search -------------------------------------------------
        traces = self.b.generate(bundles, COT_TOKENS)
        forced = ["FINAL:" not in t for t in traces]            # budget ran out
        pre = [final_prefix(t) for t in traces]
        ans = [None if f else clean_final(FINAL_RE.findall(t)[-1]) for t, f in zip(traces, forced)]
        # --- ARC (a): complete truncated traces, report only if P(null) < TAU --------
        idx = [i for i in range(n) if forced[i]]
        if idx:
            outs = self.b.generate([bundles[i] for i in idx], FINISH_TOKENS,
                                   prefixes=[pre[i] + " " for i in idx])
            for i, o in zip(idx, outs):
                ans[i] = clean_final(o)
        p_null = self.b.p_null(bundles, [p + " " for p in pre])
        for i in idx:
            if p_null[i] >= TAU:
                ans[i] = None
        # --- ARC (b): answer form, then span rule -------------------------------------
        todo = []
        for i in range(n):
            opts = allowed(bundles[i].question) if ans[i] else None
            if opts:
                s = snap(ans[i], opts)
                if s is not None:
                    ans[i] = s
                else:
                    todo.append((i, opts))
        if todo:
            picks = pick_by_logprob(self.b, [bundles[i] for i, _ in todo], [pre[i] for i, _ in todo],
                                    [[" " + o for o in opts] for _, opts in todo])
            for (i, _), o in zip(todo, picks):
                ans[i] = o.strip()
        out = []
        for i in range(n):
            a = ans[i]
            if a and WHERE_RE.search(bundles[i].question) and allowed(bundles[i].question) is None:
                a = a.split(",")[0].strip()
            out.append(json.dumps({"answer": a, "cited": [], "_forced": forced[i],
                                   "_pnull": round(p_null[i], 4)}, ensure_ascii=False))
        return out


def get_model(model_name: str, **kwargs):
    return SoSRAG(ChatModel(model_name, **kwargs))
