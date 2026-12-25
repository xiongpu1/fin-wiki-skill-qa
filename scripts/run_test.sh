#!/usr/bin/env bash
# Main experiment (8 configurations), then the same questions on larger corpora (5 configurations).
# "run_test.sh resume" skips the main run: it only repeats the questions whose wording was corrected
# (data/questions/test_corrections.jsonl), then continues with the larger corpora.
set -e
if [ "$1" = resume ]; then
  ids=$(uv run python -c "import json; print(*[x['id'] for x in map(json.loads, open('data/questions/test_corrections.jsonl', encoding='utf-8')) if x['action'] == 'question reworded'])" | tr -d '\r')
  uv run python -m fwq.run --config configs/test.json --ids $ids
else
  uv run python -m fwq.run --config configs/test.json
fi
for pages in 1200 99999; do
  uv run python -m fwq.run --config configs/test.json --pages $pages --only hybrid_rag graph_rag agent_raw ours ours_wo_wiki
done
