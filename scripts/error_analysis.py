"""Error analysis of the full method on the main experiment: every wrong answer, one main cause each.
uv run --with openpyxl python scripts/error_analysis.py [核对/错题复核表.xlsx]

The main cause is the first rule that applies:
1 question  the question or the gold answer allows another reading (judged by reading the filing pages)
2 evidence  the numbers needed never appeared, correctly labelled, in what the model was shown (computed; five corrections by reading)
3 number    the numbers were shown but another number was used
4 formula   the right numbers were combined wrongly"""
import collections
import contextlib
import io
import json
import re
import sys
from pathlib import Path

args, sys.argv = sys.argv[1:], [sys.argv[0], "test"]
with contextlib.redirect_stdout(io.StringIO()):
    import analyse as A
from fwq.data import ROOT, load, page_text

NAMES = {"evidence": "没看到所需数字", "number": "取错数字", "question": "题目或答案有争议", "formula": "算式理解错"}
READ = {  # causes decided by reading the question, the trace and the source page
    "finqa_train_2269": ("question", "同一份年报有两张表都叫“加权平均无风险利率”：期权表 1.71%→2.35%，员工购股表 0.38%→0.22%。题目没说是哪张，模型用了后者。"),
    "finqa_train_2608": ("question", "题目只问“借入证券金额”，资产表余额是 1,368.93 亿和 1,533.41 亿，模型用的是它；标准答案用的是脚注里以公允价值计量的部分（384.0 亿和 476.2 亿）。"),
    "finqa_test_145": ("question", "2005 年工业包装销售额，2005 年报写 4,935，2006 年报重述为 4,625。模型用前者，标准答案用后者，题目没说用哪份。"),
    "finqa_train_5642": ("question", "2009 年报里有两笔收购都含商标：3,100（10 年）和 224（5 年），单位千美元。题目没说是哪一笔，模型用了后者。"),
    "finqa_test_110": ("question", "题目自相矛盾：2016 年季度最高价是三季度的 118.26，题目却又指定四季度（118.09）。模型用了 118.26。"),
    "finqa_train_3470": ("evidence", "2012 年报第 86 页（21 和 18）没有搜到。证据里碰巧有数字 21，但不是估值备抵；模型把 2012 年当成 0。"),
    "finqa_train_6116": ("evidence", "2006 年报第 34 页（1.0、1.2、1.7）没有搜到。模型用 2005 年报的 2.1、1.5 和 2007 年报的 1.0 拼起来，前两个后来重述过，口径不一致。"),
    "finqa_train_506": ("evidence", "8,500 万已显示，但 2010 年末总额 1 亿没有显示：Wiki 里只有 2008、2009 年末余额，原表也没被选中。（自动检查把页码里的 100 当成了这个数字。）"),
    "finqa_test_319": ("evidence", "5,700 万已显示，但 2007 年末总额 7,000 万没有直接显示，只以“2008 年初余额”出现在 Wiki 里，模型没认出来。"),
    "finqa_train_2032": ("evidence", "租约 2034 年到期这句原文没有显示。Wiki 把到期年份误当成了办公面积的年份，模型无法识别；最后一步也没给出算式。"),
    "finqa_train_3226": ("number", "题目指明是从 2009 年起的到期表（2008 年报：42,112→27,999），模型用了 2009 年报的表（59,656→69,344）。"),
    "finqa_train_5318": ("number", "题目问 12 月（1,962,213 股 × 27.29 美元），模型用了四季度合计 7,660 万。"),
    "finqa_dev_287": ("number", "题目问总账面金额（392＋77＝469），模型用了扣除备抵后的 392。"),
    "finqa_test_551": ("number", "分母应为四季度回购 3,063,816 股，模型用了全年的 17,556,522 股。"),
    "finqa_train_1125": ("number", "归属时的市价是脚注里的每股 3.64，模型用了授予日价格 25.96。"),
    "cross_GS_securities-services_2010_2014": ("number", "1,986 是 2012 年的数，模型当成了 2010 年（应为 1,432）。"),
    "cross_AMT_american-tower-credit-facility_2004_2006": ("number", "793,000 是 2005 年末的数，模型当成了 2004 年末（应为 698,000）。"),
    "finqa_train_1434": ("formula", "应为允许负债上限 37.2 减已有负债 9.5，模型却用循环贷款额度 1.8 计算。"),
    "finqa_train_6020": ("formula", "539 和 354 本身就是两年的增加额，应直接相除；模型又算了一次增长率。"),
}


def nums(s):
    return {float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", s) if x.strip(",.")}


res = A.read(A.base / "predictions.jsonl")
facts = {x["page"]: nums(" ".join(str(v["value"]) for f in x["facts"] for v in f["values"]))
         for x in map(json.loads, (A.base / "facts.jsonl").read_text(encoding="utf-8").splitlines())}
rows = []
for i, q in A.Q.items():
    x = res["ours"][i]
    if x["correct"]:
        continue
    if i in READ:
        cause, note = READ[i]
        assert cause == "evidence" or x["operands_seen"] or cause == "question", i
    else:
        assert not x["operands_seen"], i
        cause, note = "evidence", ""
    found = x["gold_pages_seen"]
    have = all(any(v in facts.get(p, ()) for p in q["pages"]) for v in q["operands"])
    if cause == "evidence" and not note:
        note = ("相关页已搜到，但所需数字那一段没有显示。" if found else "没有搜到标准答案所在的页。") + \
               ("Wiki 里有这些数字。" if have else "整理 Wiki 时也漏掉了其中的数字。") + \
               ("模型用了别处的数字作答。" if x["answered"] else "模型没有作答。")
    rows.append({"id": i, "type": q["evidence"], "cause": cause, "judged_by": "reading" if i in READ else "rule", "page_found": found,
                 "in_wiki": have, "answered": x["answered"], "note": note,
                 "agent_raw": res["agent_raw"][i]["correct"], "ours_wo_wiki": res["ours_wo_wiki"][i]["correct"], "graph_rag": res["graph_rag"][i]["correct"]})
assert set(READ) <= {r["id"] for r in rows}
(A.base / "errors_ours.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")

out = [f"# 错题分析\n\n对象：主实验中完整方法（ours）的全部 {len(rows)} 道错题，不抽样。每题只记一个主因，规则见 scripts/error_analysis.py，逐题结果见 errors_ours.jsonl。\n"]
out.append("## 主因\n\n| 主因 | 单页题 | 跨年份题 | 合计 |\n|---|---|---|---|")
for c, n in NAMES.items():
    r = [x for x in rows if x["cause"] == c]
    k = sum(x["type"] == "T2" for x in r)
    out.append(f"| {n} | {len(r) - k} | {k} | {len(r)} |")
ev = [x for x in rows if x["cause"] == "evidence"]
cnt = collections.Counter((x["page_found"], x["in_wiki"]) for x in ev)
out.append(f"\n“没看到所需数字”的 {len(ev)} 题细分：\n\n| | Wiki 里有这些数字 | Wiki 里不全 |\n|---|---|---|")
for f, n in ((False, "没搜到所在页"), (True, "搜到页，但没显示那一段")):
    out.append(f"| {n} | {cnt[f, True]} | {cnt[f, False]} |")
out.append(f"\n其中拒答 {sum(not x['answered'] for x in ev)} 题，用别处数字作答 {sum(x['answered'] for x in ev)} 题；去掉 Wiki 后能答对 {sum(x['ours_wo_wiki'] for x in ev)} 题。")
out.append("\n## 检索到标准页的题数与看到数字后的正确率\n\n标准页：原文段落被检索到，或整页被成功打开；跨年份题要求所有页都到。“看到数字”只按数字是否出现来算，偶尔会把页码等相同的数字算进去，因此略有高估。\n\n| 配置 | 单页题到达标准页 | 单页题看到全部数字 | 跨年份题看到全部数字 | 看到数字后答对 |\n|---|---|---|---|---|")
for c in A.CONFIGS:
    s = [i for i in A.Q if A.Q[i]["type"] == "single"]
    t = [i for i in A.Q if i not in set(s)]
    reach = 0
    for i in s:
        got = set()
        for e in res[c][i]["trace"]:
            got |= {u.split("#")[0] for u in e.get("retrieved", []) if "#" in u}
            if e.get("found"):
                got |= set(re.findall(r"\w+/\d{4}/page_\d+\.pdf", e["open"]))
        # the official GraphRAG returns one text block; its page headers show which filing pages are inside
        reach += res[c][i]["gold_pages_seen"] if c == "ms_graphrag" else set(A.Q[i]["pages"]) <= got
    seen = [x for x in res[c].values() if x["operands_seen"]]
    out.append(f"| {c} | {reach}/{len(s)} | {sum(res[c][i]['operands_seen'] for i in s)}/{len(s)} | {sum(res[c][i]['operands_seen'] for i in t)}/{len(t)} | {sum(x['correct'] for x in seen)}/{len(seen)} |")
skipped, vetoed = {}, []
for i, x in res["ours"].items():
    for r, t in zip(x["trace"], x["trace"][1:]):
        if "OPEN:" in r.get("reply", "") and "search" in t:
            skipped[i] = skipped.get(i, False) or any(p in r["reply"].split("OPEN:")[-1] for p in A.Q[i]["pages"])
    if re.search(r"EXPRESSION:\W*NONE", x["trace"][-1]["reply"]) and "before_check" in x["trace"][-1]:
        vetoed.append(i)
ok = res["ours"]
out.append(f"""
## 实现上的限制（冻结方案的一部分，未在看过结果后修改）

- Wiki 限定了原文范围：WikiGuide 只从 Wiki 命中条目所引用的页里取原文。Wiki 漏掉或没搜到某页时，该页原文也不会出现。因此 ours 与 ours_wo_wiki 的差别是“用 Wiki 限定原文范围”这种用法的效果，不代表所有 Wiki 用法。
- 每步只执行第一个动作：模型同时写 SEARCH 和 OPEN 时，OPEN 被忽略。涉及 {len(skipped)} 题，其中 {sum(not ok[i]['correct'] for i in skipped)} 题答错；被忽略的正是标准页的有 {sum(skipped.values())} 题，其中 {sum(v and not ok[i]['correct'] for i, v in skipped.items())} 题答错。其他智能体配置也有同样的规则。
- 核对步骤不能撤回答案：有 {len(vetoed)} 题核对时改答“证据不足”，系统仍保留原答案，其中 {sum(not ok[i]['correct'] for i in vetoed)} 题答错。
- 分类由 AI 辅助完成；需要读题判断的 {len(READ)} 题已由作者复核，均同意（2026-12-26）。""")
(A.base / "error_analysis.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))

if args:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation
    path = Path(args[0])
    if path.exists():
        sys.exit(f"{path} already exists; not overwriting a sheet that may hold review marks")
    pages, _ = load()
    wb = Workbook()
    for title, group in (("请复核", [r for r in rows if r["judged_by"] == "reading"]), ("程序判定", [r for r in rows if r["judged_by"] == "rule"])):
        ws = wb.active if title == "请复核" else wb.create_sheet()
        ws.title = title
        head = ["序号", "题目", "标准答案", "模型答案", "模型算式", "主因（我的判断）", "说明", "标准页", "你的意见", "备注", "原页内容", "题目编号"]
        ws.append(head)
        for n, r in enumerate(group, 1):
            q, x = A.Q[r["id"]], res["ours"][r["id"]]
            text = "\n\n".join(f"[{p}]\n{page_text(pages[p])}" for p in q["pages"])
            ws.append([n, q["question"], f"{q['gold']:.6g}", "未作答" if x["pred"] is None else f"{x['pred']:.6g}", "'" + (x["expression"] or ""),
                       NAMES[r["cause"]], r["note"], "\n".join(q["pages"]), "", "", re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)[:32000], r["id"]])
        for col, w in zip("ABCDEFGHIJKL", (6, 48, 13, 13, 26, 18, 52, 24, 12, 22, 30, 24)):
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows():
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical="top")
                if c.row > 1 and isinstance(c.value, str) and c.column == 5:
                    c.value = c.value.lstrip("'")
                    c.data_type = "s"
        for c in ws[1]:
            c.font, c.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1F4E78")
        for n in range(2, ws.max_row + 1):
            ws.row_dimensions[n].height = 110
            for col in "IJ":
                ws[f"{col}{n}"].fill = PatternFill("solid", fgColor="FFF2CC")
        dv = DataValidation(type="list", formula1='"同意,不同意"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"I2:I{ws.max_row}")
        ws.freeze_panes = "C2"
    wb.save(path)
