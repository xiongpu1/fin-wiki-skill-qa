"""Tables and paired tests from saved predictions; no model needed.
uv run python scripts/analyse.py test

Predictions are re-scored against data/questions/<name>.jsonl, so corrected gold answers take effect here;
questions removed from that file are dropped. Every reported comparison was fixed before the test run."""
import json
import math
import re
import sys

import numpy as np

from fwq.data import ROOT
from fwq.run import CONFIGS, SCALES, match

name = sys.argv[1]
base = ROOT / f"results/{name}"
Q = {q["id"]: q for q in map(json.loads, (ROOT / f"data/questions/{name}.jsonl").read_text(encoding="utf-8").splitlines())}
PAIRS = [("ours", "naive_rag"), ("ours", "hybrid_rag"), ("ours", "graph_rag"), ("ours", "agent_raw"),
         ("ours", "ours_wo_wiki"), ("ours", "ours_wo_agent"), ("ours", "ours_wo_skill")]
EXPLORE = [("graph_rag", "hybrid_rag"), ("graph_rag", "agent_raw"), ("ours", "agent_raw"), ("ours", "ours_wo_wiki")]
# Fixed before the added Microsoft GraphRAG run produced any answer; kept apart from the planned family above.
ADDED = [("ms_graphrag", "graph_rag"), ("ms_graphrag", "hybrid_rag"), ("ms_graphrag", "ours")]
KINDS = [("T", "表格"), ("X", "文本"), ("TX", "混合"), ("T2", "跨年份")]


def read(path):
    out = {}
    for x in map(json.loads, path.read_text(encoding="utf-8").splitlines()):
        q = Q.get(x["id"])
        if q:
            golds = [q["gold"]] + ([-q["gold"]] if re.search(r"decreas|declin|reduction", q["question"], re.I) else [])
            x["correct"] = any(match(x["pred"], g, SCALES) for g in golds)
            x["strict"] = match(x["pred"], q["gold"])
            out.setdefault(x["config"], {})[x["id"]] = x
    return out


def ci(v, rng):
    v = np.array(v, float)
    b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


def mcnemar(w, l):
    n = w + l
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / 2 ** n) if n else 1.0


def holm(ps):
    out, top = [0.0] * len(ps), 0.0
    for r, i in enumerate(sorted(range(len(ps)), key=lambda i: ps[i])):
        top = max(top, min(1.0, ps[i] * (len(ps) - r)))
        out[i] = top
    return out


def report(res, title):
    rng = np.random.default_rng(20261225)
    ids = list(Q)
    print(f"\n## {title}\n\n| 配置 | 正确率 | 95% 区间 | 严格判分 | " + " | ".join(k for _, k in KINDS) + " | 拒答 | 答错 | 所需数字已检索到 | 输入 token | 输出 token | 调用次数 | 秒（中位数） |")
    print("|" + "---|" * 15)
    for c in CONFIGS:
        if c not in res:
            continue
        r = [res[c][i] for i in ids]
        # own generator for the added row, so the intervals reported earlier stay the same
        lo, hi = ci([x["correct"] for x in r], np.random.default_rng(20261225) if c == "ms_graphrag" else rng)

        def pct(xs, key="correct"):
            return f"{100 * sum(bool(x[key]) for x in xs) / len(xs):.1f}"
        by = [pct([x for x in r if Q[x["id"]]["evidence"] == k]) for k, _ in KINDS]
        noans = sum(not x["answered"] for x in r)
        wrong = sum(x["answered"] and not x["correct"] for x in r)

        def mean(f):
            return sum(map(f, r)) / len(r)
        print(f"| {c} | {pct(r)} | {100 * lo:.1f}–{100 * hi:.1f} | {pct(r, 'strict')} | " + " | ".join(by) +
              f" | {noans} | {wrong} | {pct(r, 'operands_seen')} | {mean(lambda x: x['usage']['in']):.0f} | {mean(lambda x: x['usage']['out']):.0f} | "
              f"{mean(lambda x: x['usage']['calls']):.1f} | {np.median([x['seconds'] for x in r]):.1f} |")
    pairs = [(a, b) for a, b in PAIRS if a in res and b in res]
    stat = []
    for a, b in pairs:
        w = sum(res[a][i]["correct"] and not res[b][i]["correct"] for i in ids)
        l = sum(res[b][i]["correct"] and not res[a][i]["correct"] for i in ids)
        lo, hi = ci([res[a][i]["correct"] - res[b][i]["correct"] for i in ids], rng)
        stat.append((a, b, w, l, 100 * (w - l) / len(ids), 100 * lo, 100 * hi, mcnemar(w, l)))
    adj = holm([s[-1] for s in stat])
    print("\n| 比较 | 只有前者对 | 只有后者对 | 差值（百分点） | 95% 区间 | p（McNemar） | p（Holm 校正） |\n" + "|" + "---|" * 7)
    for (a, b, w, l, d, lo, hi, p), h in zip(stat, adj):
        print(f"| {a} − {b} | {w} | {l} | {d:+.1f} | {lo:+.1f} – {hi:+.1f} | {p:.3f} | {h:.3f} |")

    print("\n探索性分析（看过总体结果后才加，未校正）：按题型配对，表中为“只有前者对/只有后者对，p”\n\n| 比较 | 单页题 | 跨年份题 |\n|---|---|---|")
    for a, b in EXPLORE:
        cells = []
        for cross in (False, True):
            k = [i for i in ids if (Q[i]["type"] == "cross") == cross]
            w = sum(res[a][i]["correct"] and not res[b][i]["correct"] for i in k)
            l = sum(res[b][i]["correct"] and not res[a][i]["correct"] for i in k)
            cells.append(f"{w}/{l}，{mcnemar(w, l):.4f}")
        print(f"| {a} − {b} | " + " | ".join(cells) + " |")
    if "ms_graphrag" in res:
        rows = []
        for a, b in ADDED:
            row = []
            for k in (ids, [i for i in ids if Q[i]["type"] != "cross"], [i for i in ids if Q[i]["type"] == "cross"]):
                w = sum(res[a][i]["correct"] and not res[b][i]["correct"] for i in k)
                l = sum(res[b][i]["correct"] and not res[a][i]["correct"] for i in k)
                row.append((w, l, mcnemar(w, l)))
            rows.append(row)
        adj = holm([r[0][2] for r in rows])
        print("\n主实验之后补充的官方 GraphRAG（比较对象在得到作答前确定，总体 p 在这 3 项内做 Holm 校正，分题型 p 未校正）\n\n"
              "| 比较 | 总体 | 总体 p（Holm 校正） | 单页题 | 跨年份题 |\n|---|---|---|---|---|")
        for (a, b), r, h in zip(ADDED, rows, adj):
            print(f"| {a} − {b} | " + " | ".join([f"{r[0][0]}/{r[0][1]}，{r[0][2]:.4f}", f"{h:.4f}"] + [f"{w}/{l}，{p:.4f}" for w, l, p in r[1:]]) + " |")


print(f"题数 {len(Q)}")
report(read(base / "predictions.jsonl"), "主实验")
for p in sorted(base.glob("pages_*/predictions.jsonl"), key=lambda p: int(p.parent.name[6:])):
    report(read(p), f"资料规模 {p.parent.name[6:]} 页")
