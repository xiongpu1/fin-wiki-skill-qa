# 面向财报问答的事实 Wiki 与计算 Skill

《金融智能理论与实践》课程项目。比较几种 RAG 方案，检验“智能体 + 财报事实 Wiki + 财务计算 Skill”能否让财报数字问答更准，以及提升来自哪一部分。

> 状态：试跑阶段。`results/pilot` 只用来检查流程，题量太小，不能当作结论。

## 对比配置

| 配置 | 知识组织 | 检索 | Skill |
|---|---|---|---|
| `naive_rag` | 原文切片，向量检索 | 单次 | 无 |
| `hybrid_rag` | 原文切片，BM25 + 向量（RRF） | 单次 | 无 |
| `graph_rag` | 公司—指标—页面轻量图谱 + 原文 | 单次 | 无 |
| `agent_raw` | 同 `hybrid_rag` | 智能体多步 | 无 |
| `ours` | 事实 Wiki | 智能体多步 | 有 |
| `ours_wo_wiki` | 同 `hybrid_rag` | 智能体多步 | 有 |
| `ours_wo_agent` | 事实 Wiki | 单次 | 有 |
| `ours_wo_skill` | 事实 Wiki | 智能体多步 | 无 |

- 图谱是自行实现的轻量版本，不是微软 GraphRAG。
- 图谱和 Wiki 使用同一批抽取结果；抽取时不看题目，只保留能在原页找到的数字。
- 所有配置使用同一模型，都只输出算式，由程序计算结果。
- 单次检索的材料上限相同；智能体每次检索的上限较小，但可以多次检索，实际用量见结果中的 `tokens_in`。

## 数据

- [T²-RAGBench](https://huggingface.co/datasets/G4KMU/t2-ragbench) 的 FinQA 子集（CC BY 4.0）
- [FinQA](https://github.com/czyssrs/FinQA)（MIT），用于标准证据位置和计算程序

原始数据不放在仓库里，由脚本下载并校验。处理时做了以下几步：

1. **去掉泄题的题目。** 部分改写后的问题直接写出了计算所需的数字，不查资料也能算出答案。用 `python -m fwq.data leak` 可统计。
2. **去掉答案与题意明显不符的题目**，例如问平均值但标准程序没有除法，以及是非题。
3. **修正丢失的符号。** 原数据中表格里的破折号变成了 `2014`，撇号变成了 `2019`。
4. **自建跨年份题。** 同一指标出现在两份年报中，且重叠年份的数值一致；所问的两个年份不在同一页同时出现。答案由程序计算，结果与公开题分开报告。

## 运行

需要 [uv](https://docs.astral.sh/uv/) 和一个兼容 OpenAI 接口的模型服务。

```bash
uv sync --locked
uv run python -m fwq.data download
uv run python -m fwq.data build
export FWQ_BASE_URL=http://127.0.0.1:18012/v1   # 需要密钥时另设 FWQ_API_KEY
uv run python -m fwq.run
uv run --with pytest python -m pytest -q
```

试跑使用 Qwen3-VL-30B-A3B-Instruct（vLLM 0.13.0，BF16，只用文本），温度 0。参数见 `configs/pilot.json`。

## 结果文件

- `results/pilot/facts.jsonl`：每页抽取的事实
- `results/pilot/predictions.jsonl`：每道题的检索过程、算式、判分和用量
- `results/pilot/summary.json`：汇总

判分允许 1% 相对误差。`correct` 接受百分比与小数、千与百万等单位换算；`strict` 不接受。

## 试跑结果（30 题，只用于检查流程）

| 配置 | 答对 | 单页题 | 跨年题 | 拒答 | 平均输入 token |
|---|---|---|---|---|---|
| `naive_rag` | 18/30 | 11/20 | 7/10 | 2 | 3783 |
| `hybrid_rag` | 21/30 | 13/20 | 8/10 | 1 | 3677 |
| `graph_rag` | 23/30 | 13/20 | 10/10 | 0 | 4654 |
| `agent_raw` | 25/30 | 15/20 | 10/10 | 1 | 6570 |
| `ours` | 16/30 | 8/20 | 8/10 | 11 | 7780 |
| `ours_wo_wiki` | 16/30 | 9/20 | 7/10 | 9 | 3966 |
| `ours_wo_agent` | 18/30 | 8/20 | 10/10 | 4 | 5702 |
| `ours_wo_skill` | 20/30 | 10/20 | 10/10 | 4 | 15469 |

- 完整方法目前**没有**超过基线。加入 Skill 的智能体检索次数变少、拒答变多。
- 智能体规则在看过这批题后改过一次（未检索前不得作答或拒答；最后一步只认算式），改前的汇总见 `summary_before_agent_fix.json`。因此这 30 题只能算开发集，正式测试须换用其他公司的题。
- 至少一道公开题的标准答案有误：`finqa_train_3455` 按原表应为 (188-105)/105，数据集给的是 (284-188)/188。

## 说明

- 代码和 Skill 初稿在 AI 工具协助下完成，由作者审阅。
- 数据均为公开年报，不含客户数据。结果仅用于课程研究，不构成投资建议。
