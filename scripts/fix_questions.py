"""Second check of the test questions: apply the corrections below and record old and new values.

Every question was compared again with its source page. Model answers to individual questions were not looked at.
Writes data/questions/test_corrections.jsonl. Running it twice changes nothing.
"""
import json
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "data/questions"
# old text -> (field changes or None to remove, reason)
FIX = [
    ("What was the average cash provided by continuing operations for International Paper from 2004 to 2006",
     {"gold": 1.3, "operands": [1.0, 1.2, 1.7], "program": "add(1.0, 1.2), add(#0, 1.7), divide(#1, const_3)"},
     "原算式误用除法：(1.0+1.2)/1.7/3=0.43；应为 (1.0+1.2+1.7)/3=1.3（十亿美元）"),
    ("What was Aon's total operating income for the year 2013", None,
     "原文的 16 亿美元是风险解决方案分部的营业利润，不是公司总额；答案 1492 也与同年报分部表的 1540 不符"),
    ("What is the net income margin for the year 2015, considering Aon's total revenue", None,
     "分母 7426 是风险解决方案分部收入，不是公司总收入；资料库中没有公司 2015 年总收入"),
    ("What percentage of Aon's total operating income in 2009 was attributed to the consulting segment", None,
     "分母 900 是风险解决方案分部营业利润，不是公司总额；资料库中没有公司 2009 年总额"),
    ("What is the percentage change in the net commodities value from 2016 to 2017 for Goldman Sachs",
     ("the net commodities value", "the net level 3 commodities value"), "题面漏了 level 3，数字取自第三层级资产表"),
    ("What is the total amount of loss carryforwards, including both net operating loss",
     ("total amount of loss carryforwards,", "total amount of Global Payments' loss carryforwards,"), "题面没有公司名"),
    ("What is the percentage change in aggregate rent expense for American Tower from 2003 to 2004",
     ("company's 2014 consolidated", "company's 2004 consolidated"), "题面年报年份错，来源是 2004 年报"),
    ("What was the average write-off of construction-in-progress impairment charges",
     ("in the 2014 consolidated", "in the 2005 consolidated"), "题面年报年份错，来源是 2005 年报"),
    ("What was the ratio of Citigroup's mortgage servicing rights",
     ("company's 2019 consolidated", "company's 2008 consolidated"), "题面年报年份错，来源是 2008 年报"),
    ("If all four quarters of 2010 had the same number of total shares purchased",
     ("how many total shares were purchased in 2010?", "how many total shares did Union Pacific purchase in 2010?"), "题面没有公司名"),
    ("What was the ratio of the change in estimate for the repurchase reserve in 2009",
     ("for the repurchase reserve in 2009", "for Citigroup's repurchase reserve in 2009"), "题面没有公司名"),
]


def main():
    log = D / "test_corrections.jsonl"
    if log.exists():
        print("already applied")
        return
    qs = [json.loads(x) for x in (D / "test.jsonl").read_text(encoding="utf-8").splitlines()]
    out, removed = [], set()
    for start, change, why in FIX:
        hit = [(n, q) for n, q in enumerate(qs, 1) if q["question"].startswith(start)]
        assert len(hit) == 1, (start, len(hit))
        n, q = hit[0]
        rec = {"no": n, "id": q["id"], "reason": why}
        if change is None:
            rec |= {"action": "removed", "old": {k: q[k] for k in ("question", "gold", "program")}}
            removed.add(q["id"])
        elif isinstance(change, tuple):
            assert q["question"].count(change[0]) == 1, start
            rec |= {"action": "question reworded", "old": {"question": q["question"]}}
            q["question"] = q["question"].replace(*change)
            rec["new"] = {"question": q["question"]}
        else:
            rec |= {"action": "answer corrected", "question": q["question"], "old": {k: q[k] for k in change}, "new": change}
            q.update(change)
        out.append(rec)
    dump = lambda rows: "\n".join(json.dumps(x, ensure_ascii=False) for x in rows) + "\n"
    log.write_text(dump(out), encoding="utf-8")
    (D / "test.jsonl").write_text(dump(q for q in qs if q["id"] not in removed), encoding="utf-8")
    print(f"{len(qs)} -> {len(qs) - len(removed)} questions, {len(out)} corrections")


if __name__ == "__main__":
    main()
