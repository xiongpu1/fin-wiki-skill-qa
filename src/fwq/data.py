"""Download the public data, filter leaking questions, build the question set."""
import argparse
import collections
import hashlib
import json
import random
import re
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
T2 = "https://huggingface.co/datasets/G4KMU/t2-ragbench/resolve/main/data/FinQA/{}/metadata.jsonl"
FQ = "https://raw.githubusercontent.com/czyssrs/FinQA/main/dataset/{}.json"
SHA = {"train": "5fcaf279e4e9cc93708e7f775d06f3f20d1bc142d2bb5b98545846eb84ede4e8",
       "dev": "24048e3250d4178c7fb433aea21439dca23f62abbcbd00d415d9798902a544a5",
       "test": "c2a7e3e35369836b64d1c521520189317e63b4ccf63c2e176736aff28a7aa95f"}
SPLITS = ("train", "dev", "test")


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for s in SPLITS:
        for url, p in ((T2.format(s), RAW / f"t2_{s}.jsonl"), (FQ.format(s), RAW / f"finqa_{s}.json")):
            if not p.exists():
                r = requests.get(url, timeout=300)
                r.raise_for_status()
                p.write_bytes(r.content)
        got = hashlib.sha256((RAW / f"t2_{s}.jsonl").read_bytes()).hexdigest()
        assert got == SHA[s], f"t2_{s} changed upstream"


def fix_text(s):
    """FinQA lost the backslash of unicode escapes: 2019 stands for an apostrophe in "company 2019s"."""
    return re.sub(r" ?\b2019s\b", "'s", s)


def fix_rows(rows):
    """Same artefact in tables: a body cell that is exactly 2014 is an em dash (no value)."""
    return [rows[0]] + [[r[0]] + ["-" if re.fullmatch(r"\$? ?2014", c.strip()) else c for c in r[1:]] for r in rows[1:]]


def fix_table(md):
    out = []
    for i, line in enumerate(md.split("\n")):
        cells = line.split("|")
        if i >= 2 and len(cells) > 4:  # '', index, row label, values..., ''
            cells[3:-1] = [" - " if re.fullmatch(r"\$? ?2014", c.strip()) else c for c in cells[3:-1]]
        out.append("|".join(cells))
    return "\n".join(out)


def load():
    """Return (pages, items). The two sources are aligned by index and checked by file name."""
    pages, items = {}, []
    for s in SPLITS:
        fq = json.loads((RAW / f"finqa_{s}.json").read_text(encoding="utf-8"))
        for line in (RAW / f"t2_{s}.jsonl").read_text(encoding="utf-8").split("\n"):
            if not line.strip():
                continue
            r = json.loads(line)
            f = fq[int(r["id"].split("_")[-1])]
            pid = f["filename"]
            assert pid in r["file_name"], r["id"]
            pages[pid] = {"id": pid, "ticker": r["company_symbol"], "company": r["company_name"],
                          "year": r["report_year"], "pre": fix_text(r["pre_text"]), "table": fix_table(r["table"]),
                          "post": fix_text(r["post_text"]), "rows": fix_rows(f["table"])}
            items.append((r, f))
    return pages, items


def corpus(pages, cfg, size=0):
    """Pages of the question companies; for size > 0 whole other companies are added in a fixed random order
    until the corpus holds at least that many pages, so larger corpora contain the smaller ones."""
    out = {k: p for k, p in pages.items() if p["ticker"] in cfg["companies"]}
    others = sorted({p["ticker"] for p in pages.values()} - set(cfg["companies"]))
    random.Random(cfg["seed"]).shuffle(others)
    for tic in others:
        if len(out) >= size:
            break
        out.update({k: p for k, p in pages.items() if p["ticker"] == tic})
    return out


def page_text(p):
    return "\n".join([p["pre"], p["table"], p["post"]])


def numbers(text):
    out = set()
    for m in re.findall(r"\d[\d,]*\.?\d*", text):
        try:
            out.add(float(m.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return out


def operands(program):
    p = re.sub(r"const_\w+|#\d+", "", program)
    v = {abs(float(x)) for x in re.findall(r"(?<!\w)-?\d+\.?\d*(?!\w)", p)}
    return {x for x in v if not (1985 <= x <= 2025 and x == int(x))}


def kind(f):
    g = f["qa"]["gold_inds"]
    return ("T" if any(k.startswith("table") for k in g) else "") + ("X" if any(k.startswith("text") for k in g) else "")


def leak(r, f):
    """Does the reformulated question already contain the numbers needed for the calculation?"""
    ops = operands(f["qa"]["program"])
    if not ops:
        return "no_operands"
    hit = len(ops & numbers(r["question"]))
    return "all" if hit == len(ops) else "some" if hit else "clean"


def consistent(r, f):
    """Drop yes/no items and items whose gold program contradicts the wording of the question."""
    q, prog = r["question"].lower(), f["qa"]["program"]
    if "greater" in prog or r["program_answer"] in ("yes", "no"):
        return False
    needs_division = re.search(r"\b(average|percent\w*|ratio|proportion)\b", re.sub(r"weighted[- ]average", "", q))
    return "divide" in prog or not needs_division


def _val(c):
    m = re.match(r"^-?\s*\d+\.?\d*", c.replace("$", "").replace(",", "").strip())
    return float(m.group().replace(" ", "")) if m else None


def _year(c):
    m = re.findall(r"\b(?:19|20)\d\d\b", c)
    return int(m[0]) if len(m) == 1 else None


def cross_candidates(pages, tickers):
    """Same row in two filings that overlap on at least one year with equal values (same series and
    unit); the two years asked about never appear together on one page of that company."""
    series = collections.defaultdict(list)
    page_nums = {pid: numbers(page_text(p)) for pid, p in pages.items() if p["ticker"] in tickers}
    for pid in page_nums:
        p = pages[pid]
        t = p["rows"]
        cols = [(i, _year(h)) for i, h in enumerate(t[0]) if i and _year(h)]
        if len(cols) < 2 or len({y for _, y in cols}) < len(cols):
            continue
        for row in t[1:]:
            d = {y: _val(row[i]) for i, y in cols if i < len(row) and _val(row[i]) is not None}
            lab = re.sub(r"\s+", " ", re.sub(r"\(.*?\)|[^a-z&\- ]", " ", row[0].lower())).strip()
            if len(d) >= 2 and len(lab) > 5:
                series[(p["ticker"], lab)].append((pid, d))
    out = []
    for (tic, lab), v in series.items():
        vals = collections.defaultdict(set)
        for _, d in v:
            for y, x in d.items():
                vals[y].add(x)
        best = None
        for p1, a in v:
            for p2, b in v:
                shared = set(a) & set(b)
                if p1 == p2 or not shared or any(a[y] != b[y] or not a[y] for y in shared):
                    continue
                y1, y2 = min(a), max(b)
                if y1 in b or y2 in a or y1 >= y2 or len(vals[y1]) > 1 or len(vals[y2]) > 1:
                    continue
                if not a[y1] or a[y1] == b[y2]:
                    continue
                need = {abs(a[y1]), abs(b[y2])}
                if any(need <= n for q, n in page_nums.items() if pages[q]["ticker"] == tic):
                    continue
                if best is None or y2 - y1 > best["y2"] - best["y1"]:
                    best = {"ticker": tic, "label": lab, "y1": y1, "y2": y2, "v1": a[y1], "v2": b[y2], "pages": [p1, p2]}
        if best:
            out.append(best)
    return out


def build(cfg, reviewed, screen=None):
    """screen: manually screened list of {id, evidence, keep, reason}; without it, sample at random (pilot)."""
    pages, items = load()
    rng = random.Random(cfg["seed"])
    out, seen, unique = [], set(), []
    for r, f in items:
        key = (r["company_symbol"], f["qa"]["program"])
        if r["company_symbol"] in cfg["companies"] and leak(r, f) == "clean" and consistent(r, f) and key not in seen:
            seen.add(key)
            unique.append((r, f))
    for k, n in cfg["single_page"].items():
        pool = [(r, f) for r, f in unique if kind(f) == k]
        if screen:
            keep = [x["id"] for x in screen if x["keep"] and x["evidence"] == k]
            by_id = {r["id"]: (r, f) for r, f in pool}
            chosen = [by_id[i] for i in keep]
            assert len(chosen) == n, (k, len(chosen))
        else:
            chosen = rng.sample(pool, n)
        for r, f in chosen:
            out.append({"id": r["id"], "type": "single", "evidence": k, "question": r["question"],
                        "gold": float(r["program_answer"]), "operands": sorted(operands(f["qa"]["program"])),
                        "pages": [f["filename"]], "program": f["qa"]["program"]})
    for c in reviewed:
        diff = c["v2"] - c["v1"]
        out.append({"id": f"cross_{c['ticker']}_{c['label'].replace(' ', '-')}_{c['y1']}_{c['y2']}", "type": "cross",
                    "evidence": "T2", "question": c["question"], "gold": diff / abs(c["v1"]) if c["op"] == "pct" else diff,
                    "operands": sorted({abs(c["v1"]), abs(c["v2"])}), "pages": c["pages"],
                    "program": f"{c['op']}({c['v1']} -> {c['v2']})"})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["download", "leak", "candidates", "build"])
    ap.add_argument("--config", default="configs/pilot.json")
    a = ap.parse_args()
    cfg = json.loads((ROOT / a.config).read_text(encoding="utf-8"))
    if a.cmd == "download":
        download()
    elif a.cmd == "leak":
        print(collections.Counter(leak(r, f) for r, f in load()[1]))
    elif a.cmd == "candidates":
        for c in cross_candidates(load()[0], cfg["companies"]):
            print(json.dumps(c, ensure_ascii=False))
    else:
        src = ROOT / f"data/questions/{cfg['name']}_cross_reviewed.jsonl"
        scr = ROOT / f"data/questions/{cfg['name']}_screen.jsonl"
        screen = [json.loads(x) for x in scr.read_text(encoding="utf-8").splitlines()] if scr.exists() else None
        q = build(cfg, [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x], screen)
        text = "\n".join(json.dumps(x, ensure_ascii=False) for x in q) + "\n"
        (ROOT / f"data/questions/{cfg['name']}.jsonl").write_text(text, encoding="utf-8")
        print(len(q), "questions")
