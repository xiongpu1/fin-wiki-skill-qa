---
name: finance-calc
description: Rules for turning financial-report evidence into a correct arithmetic expression.
version: 0
---
1. Fix the target first: company, metric, period(s), and whether the question asks for a change, a percentage change, a share, a ratio, a sum or an average.
2. Percentage change = (new - old) / old. "From A to B" means old = A, new = B. Keep the sign: a decrease is negative.
3. Share of a total = part / total. Check that the part is really included in that total.
4. Average over n periods = sum / n. Use only the periods the question names.
5. Match the metric name exactly. Do not swap net for gross, basic for diluted, a segment for the whole company, or a year-end balance for a yearly flow.
6. Match the period exactly. A filing for year Y usually also shows Y-1 and Y-2: read the column header, not the filing year.
7. Bring all operands to one unit before combining (thousands, millions, billions). Do not mix percentages with amounts.
8. Numbers in parentheses are negative. Ignore footnote markers.
9. If two sources disagree for the same metric and period, prefer the later filing and say so.
10. Before answering, check that every number in the expression appears in the evidence. If one is missing, look for it; do not estimate it.
