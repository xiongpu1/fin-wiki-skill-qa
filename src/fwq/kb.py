"""Three ways to organise the same filings: raw chunks, a light fact graph, a compiled fact wiki."""
import collections
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

from .data import ROOT, numbers, page_text

CACHE = ROOT / "data/cache"
_model = {}

TOPICS = ["revenue and segments", "income and expenses", "cash flow and liquidity", "debt and borrowings", "leases and commitments",
          "income taxes", "equity and share repurchases", "stock compensation", "pensions and benefits",
          "assets, inventory and receivables", "acquisitions and goodwill", "risk, market and derivatives", "operations and properties", "other"]

EXTRACT_PROMPT = """You are building a fact base from one page of a company's annual report.
Company: {company} ({ticker}). Filing year: {year}.
List every numeric fact on the page, from the table AND from the running text.
- metric: a self-contained name (for example "net cash provided by operating activities", "2006 notes, interest rate"); include the segment, plan or instrument when the page names one.
- unit: for example "USD millions", "USD thousands", "percent", "shares millions", "USD per share". Use "unknown" if the page does not say.
- values: one entry per period, with the period as written (year or date) and the number copied exactly from the page; use a leading minus for negative numbers.
Do not calculate, round or invent anything.

Output plain text only. First line: TOPIC: one of {topics}
Then one line per metric, fields separated by " | ", periods separated by " ; ":
metric | unit | period=value ; period=value

PAGE
{page}"""


def tokens(text):
    """Length estimate used for every context budget. Qwen spends about one token per digit, so
    number-dense text (wiki, tables) must not be counted like prose."""
    digits = sum(c.isdigit() for c in text)
    return digits + (len(text) - digits) // 4


def header(p):
    return f"[{p['id']}] {p['company']} annual report, filing year {p['year']}"


def embed(texts, model):
    """Normalised embeddings; each text is embedded once and kept on disk, so growing corpora reuse vectors."""
    stem = CACHE / f"vec/{model.replace('/', '_')}"
    stem.parent.mkdir(parents=True, exist_ok=True)
    keys = [hashlib.sha256(x.encode()).hexdigest()[:20] for x in texts]
    have, vec = [], None
    if stem.with_suffix(".json").exists():
        have = json.loads(stem.with_suffix(".json").read_text())
        vec = np.load(stem.with_suffix(".npy"))
    pos = {k: i for i, k in enumerate(have)}
    new = {k: x for k, x in zip(keys, texts) if k not in pos}
    if new:
        # similar lengths together: less padding, same vectors
        order = sorted(new, key=lambda k: len(new[k]))
        v = _embed([new[k] for k in order], model)
        vec = v if vec is None else np.vstack([vec, v])
        have += order
        pos = {k: i for i, k in enumerate(have)}
        np.save(stem.with_suffix(".npy"), vec)
        stem.with_suffix(".json").write_text(json.dumps(have))
    return vec[[pos[k] for k in keys]]


def _embed(texts, model):
    if model not in _model:
        _model[model] = TextEmbedding(model, cache_dir=str(CACHE / "fastembed"))
    v = np.array(list(_model[model].embed(texts, batch_size=64)))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def words(t):
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", t.lower())


class Index:
    """Units are dicts with id, text, pages. mode: vector | hybrid (BM25 + vector, reciprocal rank fusion)."""

    def __init__(self, units, model, mode="hybrid", vec=None):
        self.units, self.model, self.mode = units, model, mode
        self.vec = embed([u["text"][:2000] for u in units], model) if vec is None else vec
        self.bm = BM25Okapi([words(u["text"]) for u in units])

    def rank(self, query):
        q = _embed(["Represent this sentence for searching relevant passages: " + query], self.model)[0]
        order = np.argsort(-(self.vec @ q), kind="stable")
        if self.mode == "vector":
            return [int(i) for i in order]
        score = collections.defaultdict(float)
        for r, i in enumerate(order[:200]):
            score[int(i)] += 1 / (60 + r)
        for r, i in enumerate(np.argsort(-self.bm.get_scores(words(query)), kind="stable")[:200]):
            score[int(i)] += 1 / (60 + r)
        return sorted(score, key=lambda i: (-score[i], i))

    def search(self, query, budget):
        out, used = [], 0
        for i in self.rank(query):
            u = self.units[i]
            n = tokens(u["text"])
            if used + n > budget:
                if used > budget * 0.7:
                    break
                continue
            out.append(u)
            used += n
        return out


def raw_units(pages):
    """Table kept whole with its neighbouring sentences; running text split into ~250-token chunks."""
    units = []
    for p in pages.values():
        h = header(p)
        parts = []
        for name in ("pre", "post"):
            cur = ""
            for sent in re.split(r"(?<=[.;]) ", p[name]):
                if cur and tokens(cur + sent) > 250:
                    parts.append(cur)
                    cur = ""
                cur += sent + " "
            if cur.strip():
                parts.append(cur)
        parts.append(p["pre"][-300:] + "\n" + p["table"])
        units += [{"id": f"{p['id']}#{i}", "text": h + "\n" + x.strip(), "pages": [p["id"]]} for i, x in enumerate(parts)]
    return units


def extract_facts(pages, llm, name):
    """One LLM call per page, question-independent. A value is kept only if that number is on the page."""
    path = ROOT / f"results/{name}/facts.jsonl"
    done = {}
    if path.exists():
        done = {x["page"]: x for x in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    todo = [p for p in pages.values() if p["id"] not in done]

    def one(p):
        text = page_text(p)
        prompt = EXTRACT_PROMPT.format(company=p["company"], ticker=p["ticker"], year=p["year"], page=text[:24000], topics=", ".join(f'"{x}"' for x in TOPICS))
        reply, usage = llm.text([{"role": "user", "content": prompt}], max_tokens=5000)
        rec = {"page": p["id"], "usage": usage, "truncated": usage["out"] >= 5000, "topic": "other", "facts": [], "dropped": 0}
        have = numbers(text)
        for line in reply.splitlines():
            if line.upper().startswith("TOPIC:"):
                rec["topic"] = next((x for x in TOPICS if x in line.lower()), "other")
            parts = [x.strip() for x in line.split("|")]
            if len(parts) != 3:
                continue
            vals = [v.rsplit("=", 1) for v in parts[2].split(";") if "=" in v]
            good = [{"period": a.strip(), "value": b.strip()} for a, b in vals if numbers(b) and numbers(b) <= have]
            rec["dropped"] += len(vals) - len(good)
            if good:
                rec["facts"].append({"metric": parts[0].lstrip("-* "), "unit": parts[1], "values": good})
        return rec

    if todo:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Saved as they finish: waiting for whole batches left the GPU idle behind a few long pages.
        with ThreadPoolExecutor(llm.workers) as ex, path.open("a", encoding="utf-8", newline="\n") as h:
            for i, job in enumerate(as_completed([ex.submit(one, p) for p in todo]), 1):
                rec = job.result()
                done[rec["page"]] = rec
                h.write(json.dumps(rec, ensure_ascii=False) + "\n")
                h.flush()
                if i % 128 == 0 or i == len(todo):
                    print(f"facts {i}/{len(todo)}", flush=True)
        rows = [json.dumps(done[k], ensure_ascii=False) for k in sorted(done)]
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return {k: done[k] for k in pages}


def _norm(metric):
    return " ".join(w for w in words(metric) if w not in {"the", "of", "and", "a"})


def _merge(pages, facts):
    """company -> topic -> (metric, unit) -> period -> value -> [pages]"""
    wiki = collections.defaultdict(lambda: collections.defaultdict(dict))
    for pid, rec in facts.items():
        for f in rec["facts"]:
            key = (_norm(f["metric"]), f["unit"].lower())
            e = wiki[pages[pid]["company"]][rec["topic"]].setdefault(key, {"metric": f["metric"], "unit": f["unit"], "periods": {}})
            for v in f["values"]:
                e["periods"].setdefault(v["period"].strip(), {}).setdefault(v["value"].strip(), []).append(pid)
    return wiki


def _entry(e, alias=None):
    alias = alias or {}
    cells = []
    for per in sorted(e["periods"], key=lambda s: (re.findall(r"(?:19|20)\d\d", s) or ["9999"])[-1]):
        vals = e["periods"][per]
        cell = " / ".join(f"{v} [{', '.join(alias.get(p, p) for p in sorted(set(ps)))}]" for v, ps in vals.items())
        cells.append(f"{per}: {cell}" + (" (CONFLICT)" if len(vals) > 1 else ""))
    return f"- {e['metric']} ({e['unit']}): " + "; ".join(cells)


def _sources(e):
    return sorted({p for vals in e["periods"].values() for ps in vals.values() for p in ps})


def wiki_units(pages, facts):
    """Company x topic wiki pages; the same metric is merged across filings into one series with sources."""
    units = []
    for company, topics in sorted(_merge(pages, facts).items()):
        for topic, entries in sorted(topics.items()):
            groups, size = [[]], 0
            for k in sorted(entries):
                n = tokens(_entry(entries[k], {p: "S1" for p in _sources(entries[k])}))
                if groups[-1] and size + n > 250:
                    groups.append([])
                    size = 0
                groups[-1].append(entries[k])
                size += n
            for i, g in enumerate(groups, 1):
                title = f"WIKI {company} / {topic} / part {i}"
                src = sorted({p for e in g for p in _sources(e)})
                alias = {p: f"S{n}" for n, p in enumerate(src, 1)}
                head = title + "\nSources: " + ", ".join(f"{a} = {p}" for p, a in alias.items())
                units.append({"id": title, "text": head + "\n" + "\n".join(_entry(e, alias) for e in g), "pages": src})
    return units


class WikiGuide:
    """The wiki as a table of contents: wiki entries (at most half of the budget) say which filing pages hold
    the metric; the best matching source text of exactly those pages fills the rest."""

    def __init__(self, wiki_index, raw_index):
        self.wiki, self.raw = wiki_index, raw_index

    def search(self, query, budget):
        out = self.wiki.search(query, budget // 2)
        cited = {p for u in out for p in u["pages"]}
        used = sum(tokens(u["text"]) for u in out)
        for i in self.raw.rank(query):
            u = self.raw.units[i]
            if u["pages"][0] in cited and used + tokens(u["text"]) <= budget:
                out.append(u)
                used += tokens(u["text"])
        return out


class Graph:
    """Light GraphRAG: company-metric nodes and page nodes joined by fact edges.
    Seed with metric nodes, expand to metrics sharing the seeds' pages, then add source text of those pages."""

    def __init__(self, pages, facts, raw_index, model):
        self.raw = raw_index
        self.nodes, self.by_page = [], collections.defaultdict(list)
        for company, topics in _merge(pages, facts).items():
            for entries in topics.values():
                for e in entries.values():
                    i = len(self.nodes)
                    self.nodes.append({"id": f"node{i}", "text": f"{company} | {_entry(e)[2:]}",
                                       "name": f"{company} {e['metric']}", "pages": _sources(e)})
                    for p in self.nodes[i]["pages"]:
                        self.by_page[p].append(i)
        self.index = Index([{"id": n["id"], "text": n["name"], "pages": n["pages"]} for n in self.nodes], model)
        self.chunks = collections.defaultdict(list)
        for i, u in enumerate(raw_index.units):
            self.chunks[u["pages"][0]].append(i)

    def search(self, query, budget):
        seeds = self.index.rank(query)[:12]
        near = collections.Counter(p for i in seeds for p in self.nodes[i]["pages"])
        expand = [j for p, _ in near.most_common(3) for j in self.by_page[p]]
        out, used = [], 0
        for i in dict.fromkeys(seeds + expand):
            n = tokens(self.nodes[i]["text"])
            if used + n <= budget * 0.5:
                out.append(self.nodes[i])
                used += n
        rank = {i: r for r, i in enumerate(self.raw.rank(query))}
        for i in sorted((i for p in near for i in self.chunks[p]), key=lambda i: rank.get(i, 10 ** 6)):
            u = self.raw.units[i]
            if used + tokens(u["text"]) <= budget:
                out.append(u)
                used += tokens(u["text"])
        return out
