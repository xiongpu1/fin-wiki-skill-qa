"""Run the eight configurations and score them."""
import argparse
import ast
import itertools
import json
import math
import operator
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from .data import ROOT, corpus, load, numbers, page_text
from .kb import Graph, Index, WikiGuide, extract_facts, header, raw_units, wiki_units

# name: (knowledge base, agent?, final check: None | "skill" | "plain")
# "plain" is the control for the skill: the same extra turn, without the rules.
CONFIGS = {
    "naive_rag": ("raw_vector", False, None),
    "hybrid_rag": ("raw", False, None),
    "graph_rag": ("graph", False, None),
    "agent_raw": ("raw", True, None),
    "ours": ("wiki", True, "skill"),
    "ours_wo_wiki": ("raw", True, "skill"),
    "ours_wo_agent": ("wiki", False, "skill"),
    "ours_wo_skill": ("wiki", True, "plain"),
    "ms_graphrag": ("ms", False, None),  # added after the main test, see scripts/ms_graphrag.py
}
MAIN = [c for c in CONFIGS if c != "ms_graphrag"]



class Contexts:
    """Contexts built beforehand by the official Microsoft GraphRAG local search, one per question."""

    def __init__(self, path):
        self.of = json.loads(path.read_text(encoding="utf-8"))

    def search(self, query, budget):
        return [{"id": "ms_graphrag", "text": self.of[query]}]


BASE = """You answer numeric questions about companies' annual reports using only the evidence provided.
Think briefly, then finish with exactly these two lines:
EXPRESSION: one arithmetic expression made of numbers copied from the evidence and + - * / ( ). A program evaluates it. No commas, units, names or percent signs. For a percentage, give the fraction, for example (120-100)/100.
EVIDENCE: ids of the filing pages you used, for example ABC/2010/page_12.pdf
If the evidence is not sufficient, write EXPRESSION: NONE"""
AGENT = """

You work in steps, at most {n}. You have no evidence at the start. Each reply is one short thought followed by exactly one action:
SEARCH: words to look up in the knowledge base (search again with other words, another year or another metric when something is missing)
OPEN: id of one filing page to read in full
or the final EXPRESSION and EVIDENCE lines.
Stop after the action; the system replies with the result."""

CHECK = """Before this answer is accepted, check the expression against the evidence above{rules}
Then repeat the two final lines (EXPRESSION and EVIDENCE), corrected if needed, unchanged if already right."""

PAGE_ID = r"[A-Z.]+/\d{4}/page_\d+\.pdf"


class LLM:
    def __init__(self, cfg, workers=36):
        # several comma-separated servers of the same model share the requests in turn
        self.urls = [u.strip() + "/chat/completions" for u in os.environ.get("FWQ_BASE_URL", "http://127.0.0.1:18012/v1").split(",")]
        self.turn = itertools.count()
        self.key = os.environ.get("FWQ_API_KEY", "none")
        self.cfg, self.workers = cfg, workers * len(self.urls)

    def text(self, messages, max_tokens):
        body = {"model": self.cfg["model"], "temperature": self.cfg["temperature"], "seed": self.cfg["seed"],
                "messages": messages, "max_tokens": max_tokens}
        turn = next(self.turn)
        for attempt in range(40):  # a dropped connection to the model server must not end the run
            try:
                r = requests.post(self.urls[(turn + attempt) % len(self.urls)], json=body, headers={"Authorization": f"Bearer {self.key}"}, timeout=300)
                r.raise_for_status()
                break
            except (requests.ConnectionError, requests.Timeout):
                if attempt == 39:
                    raise
                time.sleep(min(3 * (attempt + 1), 15))
        d = r.json()
        usage = {"in": d["usage"]["prompt_tokens"], "out": d["usage"]["completion_tokens"], "calls": 1}
        return d["choices"][0]["message"]["content"] or "", usage

    def map(self, fn, xs):
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(fn, xs))


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
       ast.USub: operator.neg, ast.UAdd: operator.pos}


def evaluate(expr):
    """Arithmetic only; returns None when the expression is empty or invalid."""
    def ev(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.operand))
        raise ValueError("not arithmetic")
    try:
        return float(ev(ast.parse(expr.replace(",", "").replace("$", "").strip(), mode="eval").body))
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
        return None


def parse(reply, final=False):
    """Return (action, argument, evidence). The first action line wins, so invented results after it are ignored.
    On the final step only an EXPRESSION line counts."""
    names = "EXPRESSION" if final else "SEARCH|OPEN|EXPRESSION"
    m = re.search(rf"^\W*({names})\W*:\**[ \t]*(.*)$", reply, re.M)
    if not m:
        return None, "", []
    return m.group(1), m.group(2).strip(" `*"), re.findall(PAGE_ID, reply[m.end():])


def match(pred, gold, scales=(1,)):
    return pred is not None and any(math.isclose(pred * s, gold, rel_tol=0.01, abs_tol=1e-6) for s in scales)


SCALES = (1, 100, 0.01, 1e3, 1e-3, 1e6, 1e-6)


def show(units):
    return "\n\n".join(u["text"] for u in units) or "(nothing found)"


def solve(q, conf, kbs, pages, llm, cfg, skill):
    kb_name, agent, check = CONFIGS[conf]
    kb = kbs[kb_name]
    system = BASE + (AGENT.format(n=cfg["max_steps"]) if agent else "")
    usage = {"in": 0, "out": 0, "calls": 0}
    seen, trace, expr, evidence, status = "", [], "", [], "bad_format"
    t0 = time.time()
    user = f"QUESTION\n{q['question']}"
    if not agent:
        units = kb.search(q["question"], cfg["context_tokens"])
        seen = show(units)
        user = f"EVIDENCE\n{seen}\n\n{user}"
        trace.append({"retrieved": [u["id"] for u in units]})
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for left in range(cfg["max_steps"] if agent else 1, 0, -1):
        if agent and left == 1:
            msgs[-1]["content"] += "\n\nThis is the last step: give the EXPRESSION and EVIDENCE lines now."
        reply, u = llm.text(msgs, 1500)
        for k in usage:
            usage[k] += u[k]
        act, arg, evidence = parse(reply, final=left == 1)
        trace.append({"reply": reply})
        if act == "EXPRESSION" and agent and not seen and left > 1:
            # Same rule for every agent: no answer and no abstention before any evidence has been looked up.
            msgs += [{"role": "assistant", "content": reply},
                     {"role": "user", "content": f"You have not looked anything up yet. Use SEARCH: first.\n\n({left - 1} steps left)"}]
            continue
        if act == "EXPRESSION":
            expr = arg
            status = "abstain" if not arg or arg.upper().startswith("NONE") else "ok"
            break
        if not agent or left == 1:
            break
        if act == "SEARCH":
            units = kb.search(arg or q["question"], cfg["search_tokens"])
            res = show(units)
            trace.append({"search": arg, "retrieved": [x["id"] for x in units]})
        elif act == "OPEN":
            pid = (re.findall(PAGE_ID, arg) or [""])[0]
            res = header(pages[pid]) + "\n" + page_text(pages[pid])[:12000] if pid in pages else "No such page id."
            trace.append({"open": arg, "found": pid in pages})
        else:
            res = "No action found. Use SEARCH:, OPEN: or the EXPRESSION and EVIDENCE lines."
        if act:
            seen += "\n" + res
        msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": f"RESULT\n{res}\n\n({left - 1} steps left)"}]
    if check and status == "ok":
        # The rules arrive only after an answer exists, so they cannot influence the search.
        rules = " and these calculation rules:\n" + skill if check == "skill" else "."
        msgs += [{"role": "assistant", "content": reply}, {"role": "user", "content": CHECK.format(rules=rules)}]
        reply, u = llm.text(msgs, 1500)
        for k in usage:
            usage[k] += u[k]
        act, arg, ev = parse(reply, final=True)
        trace.append({"before_check": expr, "reply": reply})
        if evaluate(arg) is not None:
            expr, evidence = arg, ev or evidence
    pred = evaluate(expr) if status == "ok" else None
    if status == "ok" and pred is None:
        status = "bad_expression"
    # "What was the decrease ...": annotators use both signs, so the sign is not scored for such questions.
    golds = [q["gold"]] + ([-q["gold"]] if re.search(r"decreas|declin|reduction", q["question"], re.I) else [])
    return {"id": q["id"], "config": conf, "type": q["type"], "evidence_type": q["evidence"], "gold": q["gold"], "pred": pred,
            "correct": any(match(pred, g, SCALES) for g in golds), "strict": match(pred, q["gold"]), "status": status,
            "answered": pred is not None, "operands_seen": set(q["operands"]) <= numbers(seen),
            "gold_pages_seen": all(p in seen for p in q["pages"]), "expression": expr, "evidence": evidence,
            "usage": usage, "seconds": round(time.time() - t0, 2), "trace": trace}


def summarise(rows):
    out = {}
    for c in CONFIGS:
        r = [x for x in rows if x["config"] == c]
        if not r:
            continue

        def rate(key, sub):
            return f"{sum(bool(x[key]) for x in sub)}/{len(sub)}"
        out[c] = {"correct": rate("correct", r), "strict": rate("strict", r),
                  "single": rate("correct", [x for x in r if x["type"] == "single"]),
                  "cross": rate("correct", [x for x in r if x["type"] == "cross"]),
                  "answered": rate("answered", r), "abstain": sum(x["status"] == "abstain" for x in r),
                  "bad_output": sum(x["status"].startswith("bad") for x in r), "operands_seen": rate("operands_seen", r),
                  "calls": round(sum(x["usage"]["calls"] for x in r) / len(r), 1),
                  "tokens_in": round(sum(x["usage"]["in"] for x in r) / len(r)),
                  "tokens_out": round(sum(x["usage"]["out"] for x in r) / len(r)),
                  "seconds": round(sum(x["seconds"] for x in r) / len(r), 1)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pilot.json")
    ap.add_argument("--only", nargs="*", default=MAIN)
    ap.add_argument("--pages", type=int, default=0, help="grow the corpus to at least this many pages")
    ap.add_argument("--ids", nargs="*", help="re-run only these questions, e.g. after their wording was corrected")
    a = ap.parse_args()
    cfg = json.loads((ROOT / a.config).read_text(encoding="utf-8"))
    pages = corpus(load()[0], cfg, a.pages)
    qs = [json.loads(x) for x in (ROOT / f"data/questions/{cfg['name']}.jsonl").read_text(encoding="utf-8").splitlines()]
    llm = LLM(cfg)
    t0 = time.time()
    facts = extract_facts(pages, llm, cfg["name"])
    n = sum(len(f["values"]) for r in facts.values() for f in r["facts"])
    print(f"{len(pages)} pages, {n} values kept, {sum(r['dropped'] for r in facts.values())} dropped, "
          f"{sum(r['truncated'] for r in facts.values())} truncated and {sum(not r['facts'] for r in facts.values())} empty pages, "
          f"{time.time() - t0:.0f}s", flush=True)
    raw, wiki, em = raw_units(pages), wiki_units(pages, facts), cfg["embed_model"]
    kbs = {"raw": Index(raw, em), }
    kbs["wiki"] = WikiGuide(Index(wiki, em), kbs["raw"])
    kbs["raw_vector"] = Index(raw, em, "vector", vec=kbs["raw"].vec)
    kbs["graph"] = Graph(pages, facts, kbs["raw"], em)
    if "ms_graphrag" in a.only:
        kbs["ms"] = Contexts(ROOT / f"data/cache/ms_contexts_{cfg['name']}.json")
    print(f"units: raw {len(raw)}, wiki {len(wiki)}, graph {len(kbs['graph'].nodes)}, {time.time() - t0:.0f}s", flush=True)
    skill = (ROOT / "skills/finance-calc/SKILL.md").read_text(encoding="utf-8").split("---", 2)[2].strip()
    out = ROOT / f"results/{cfg['name']}" / (f"pages_{len(pages)}" if a.pages else "")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "predictions.jsonl"
    old = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    if a.ids:
        qs = [q for q in qs if q["id"] in a.ids]
    rows = [x for x in old if x["config"] not in a.only or (a.ids and x["id"] not in a.ids)]
    for c in a.only:  # checkpoint after every configuration
        rows += llm.map(lambda q: solve(q, c, kbs, pages, llm, cfg, skill), qs)
        path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n", encoding="utf-8")
        print(c, summarise(rows)[c], f"{time.time() - t0:.0f}s", flush=True)
    s = summarise(rows)
    (out / "summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
