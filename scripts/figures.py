"""Paper figures, drawn from the saved predictions.
uv run --with matplotlib python scripts/figures.py 交付/图"""
import contextlib
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out, sys.argv = Path(sys.argv[1]), [sys.argv[0], "test"]
with contextlib.redirect_stdout(io.StringIO()):
    import analyse as A
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": ["Microsoft YaHei"], "font.size": 9, "axes.unicode_minus": False, "text.color": "#191919",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#191919"})
NAME = {"naive_rag": "向量 RAG", "hybrid_rag": "混合检索 RAG", "graph_rag": "轻量图谱 RAG", "agent_raw": "智能体＋原文", "ours": "完整方法",
        "ours_wo_wiki": "去掉 Wiki", "ours_wo_agent": "去掉智能体", "ours_wo_skill": "去掉 Skill 规则", "ms_graphrag": "微软 GraphRAG"}
BLUE, ORANGE, AQUA, YELLOW, PINK = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"


def save(fig, name):
    fig.savefig(out / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def acc(res, c, cross=None):
    r = [x["correct"] for i, x in res[c].items() if cross is None or (A.Q[i]["type"] != "single") == cross]
    return 100 * sum(r) / len(r)


# 图1 方法流程
fig, ax = plt.subplots(figsize=(7.0, 2.9))
ax.set(xlim=(0, 100), ylim=(0, 42))
ax.axis("off")


def box(x, y, w, h, title, text, fill="#ffffff"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fill, ec="#666666", lw=0.9))
    ax.text(x + w / 2, y + h - 3, title, ha="center", va="center", weight="bold", fontsize=9)
    ax.text(x + w / 2, y + (h - 5) / 2, text, ha="center", va="center", fontsize=7.5, color="#444444", linespacing=1.5)


def arrow(a, b):
    ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1, shrinkA=0, shrinkB=0))


ax.text(0, 40, "离线：整理资料（不看题目）", fontsize=8, color="#666666")
ax.text(0, 18, "在线：回答问题", fontsize=8, color="#666666")
box(0, 23, 24, 14, "财报页面", "正文与表格\n切成原文片段")
box(38, 23, 24, 14, "事实抽取", "指标、单位、期间、数值\n只留原页上有的数字")
box(76, 23, 24, 14, "事实 Wiki", "按公司与主题合并多年数据\n每个数值标注来源页", "#e4f0fd")
box(0, 1, 16, 14, "问题", "英文财报\n数值问题")
box(24, 1, 30, 14, "智能体检索（最多 6 步）", "搜索 Wiki，再取来源页原文\n或打开整页", "#e4f0fd")
box(62, 1, 18, 14, "Skill 核对", "给出算式后\n按 10 条规则检查", "#e4f0fd")
box(88, 1, 12, 14, "程序计算", "执行算式\n得到答案")
arrow((24, 30), (38, 30)); arrow((62, 30), (76, 30)); arrow((16, 8), (24, 8)); arrow((54, 8), (62, 8)); arrow((80, 8), (88, 8))
ax.plot([88, 88, 45], [23, 19, 19], color="#666666", lw=1)
arrow((45, 19), (45, 15))
save(fig, "图1_方法流程")

# 图2 两类题的正确率
res = A.read(A.base / "predictions.jsonl")
fig, ax = plt.subplots(figsize=(5.8, 3.9))
for k, c in enumerate(NAME):
    for off, cross, col in ((-0.19, False, BLUE), (0.19, True, ORANGE)):
        v = acc(res, c, cross)
        ax.barh(k + off, v, 0.34, color=col, label=("跨年份题（50 题）" if cross else "单页题（147 题）") if k == 0 else None)
        ax.text(v + 1, k + off, f"{v:.1f}", va="center", fontsize=8)
ax.set(yticks=range(len(NAME)), yticklabels=NAME.values(), xlim=(0, 100), xlabel="正确率（%）")
ax.invert_yaxis()
ax.tick_params(length=0)
ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.spines["left"].set_color("#bbbbbb")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=2, frameon=False)
save(fig, "图2_分题型正确率")

# 图3 资料规模
sizes = [533, 1232, 2789]
runs = [res] + [A.read(A.base / f"pages_{n}/predictions.jsonl") for n in sizes[1:]]
fig, ax = plt.subplots(figsize=(5.8, 3.4))
for c, col, m, ls in (("hybrid_rag", BLUE, "o", "-"), ("ours", ORANGE, "D", "-"), ("agent_raw", AQUA, "^", "-"), ("graph_rag", YELLOW, "s", "-"), ("ours_wo_wiki", PINK, "v", "--")):
    ax.plot(range(3), [acc(r, c) for r in runs], color=col, marker=m, ls=ls, lw=2, ms=7, mec="white", label=NAME[c])
ax.set(xticks=range(3), xticklabels=[f"{n:,} 页" for n in sizes], ylim=(50, 90), xlim=(-0.2, 2.2), ylabel="正确率（%）", xlabel="资料库规模")
ax.grid(axis="y", color="#e6e6e6", lw=0.7)
ax.set_axisbelow(True)
ax.tick_params(length=0)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#bbbbbb")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=5, frameon=False, fontsize=8, columnspacing=1.2, handlelength=1.8)
save(fig, "图3_资料规模")
