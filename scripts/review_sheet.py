"""Make the Excel sheet used to check the gold answers by hand.
uv run --with openpyxl python scripts/review_sheet.py configs/test.json 核对/正式题核对表.xlsx"""
import json
import re
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from fwq.data import ROOT, load, page_text

cfg = json.loads((ROOT / sys.argv[1]).read_text(encoding="utf-8"))
out = Path(sys.argv[2])
if out.exists():
    sys.exit(f"{out} already exists; not overwriting a sheet that may hold review marks")
pages, items = load()
fin = {r["id"]: f for r, f in items}
qs = [json.loads(x) for x in (ROOT / f"data/questions/{cfg['name']}.jsonl").read_text(encoding="utf-8").splitlines()]
KIND = {"T": "表格", "X": "文本", "TX": "表格+文本", "T2": "跨年份（自建）"}


def readable(q):
    if q["type"] == "cross":
        op, a, b = re.match(r"(\w+)\((\S+) -> (\S+)\)", q["program"]).groups()
        return f"({b} - {a}) / |{a}|" if op == "pct" else f"{b} - {a}"
    done = []
    for op, args in re.findall(r"(\w+)\(([^()]*)\)", q["program"]):
        a, b = [x.strip() for x in args.split(",")]
        a, b = [f"({done[int(x[1:])]})" if x.startswith("#") else x.replace("const_m1", "-1").replace("const_", "") for x in (a, b)]
        done.append(f"{a} {dict(add='+', subtract='-', multiply='×', divide='÷')[op]} {b}")
    return done[-1]


def evidence(q):
    if q["type"] == "single":
        return "\n".join(fin[q["id"]]["qa"]["gold_inds"].values())
    parts = []
    for pid in q["pages"]:
        rows = pages[pid]["rows"]
        hit = [r for r in rows[1:] if any(re.search(rf"(?<![\d.]){re.escape(f'{v:g}')}(?![\d])", " ".join(r).replace(",", "")) for v in q["operands"])]
        parts.append(f"[{pid}] " + " | ".join(rows[0]) + "\n" + "\n".join(" | ".join(r) for r in hit[:3]))
    return "\n".join(parts)


wb = Workbook()
ws = wb.active
ws.title = "核对"
ws.append(["序号", "类型", "公司", "问题", "标准答案", "计算过程", "证据摘录", "原页1", "原页2", "核对结果", "正确答案或备注", "题目编号"])
src = wb.create_sheet("原页")
src.append(["页面编号", "内容"])
row_of = {}
for pid in dict.fromkeys(p for q in qs for p in q["pages"]):
    src.append([pid, page_text(pages[pid])[:32000]])
    row_of[pid] = src.max_row
for n, q in enumerate(qs, 1):
    g = q["gold"]
    ratio = q["type"] == "cross" and q["program"].startswith("pct") or re.search(r"percent|proportion|portion", q["question"], re.I) and abs(g) < 5
    shown = f"{g:.4g}（即 {g * 100:.2f}%）" if ratio else f"{g:,.10g}" if abs(g) >= 1000 else f"{g:.6g}"
    ws.append([n, KIND[q["evidence"]], pages[q["pages"][0]]["company"], q["question"], shown, readable(q), evidence(q)[:3000],
               *(q["pages"] + [""])[:2], "", "", q["id"]])
    for col, pid in zip("HI", q["pages"]):
        c = ws[f"{col}{n + 1}"]
        c.hyperlink = f"#'原页'!B{row_of[pid]}"
        c.font = Font(color="0563C1", underline="single")
last = ws.max_row
dv = DataValidation(type="list", formula1='"正确,答案错,题意不清"', allow_blank=True)
ws.add_data_validation(dv)
dv.add(f"J2:J{last}")
for col, w in zip("ABCDEFGHIJKL", (6, 12, 18, 55, 20, 32, 70, 22, 22, 12, 28, 24)):
    ws.column_dimensions[col].width = w
src.column_dimensions["A"].width, src.column_dimensions["B"].width = 24, 160
for sheet in (ws, src):
    sheet.freeze_panes = "A2"
    for c in sheet[1]:
        c.font, c.fill = Font(bold=True), PatternFill("solid", fgColor="D9E2F3")
    for row in sheet.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
ws.auto_filter.ref = f"A1:L{last}"
ws.conditional_formatting.add(f"A2:L{last}", FormulaRule(formula=['$J2="正确"'], fill=PatternFill("solid", bgColor="E2F0D9")))
ws.conditional_formatting.add(f"A2:L{last}", FormulaRule(formula=['OR($J2="答案错",$J2="题意不清")'], fill=PatternFill("solid", bgColor="FCE4D6")))
out.parent.mkdir(parents=True, exist_ok=True)
wb.save(out)
print(len(qs), "questions,", len(row_of), "pages ->", out)
