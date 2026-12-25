"""Microsoft GraphRAG (official package, v3.3.0) as an extra baseline.

  uv run python scripts/ms_graphrag.py input  --config configs/test.json --dir data/cache/ms_test
  uv run python scripts/ms_graphrag.py embed                       # serves the same bge-small vectors, keep running
  python -m graphrag index --root data/cache/ms_test               # in a separate environment with graphrag==3.3.0
  python scripts/ms_graphrag.py contexts --config configs/test.json --dir data/cache/ms_test    # same environment
  uv run python -m fwq.run --config configs/test.json --only ms_graphrag

Indexing and local search are the official code with its default prompts and parameters (configs/ms_graphrag.yaml).
Only the last step, writing the arithmetic expression, uses the same prompt as every other configuration."""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def make_input(cfg, d, limit):
    from fwq.data import corpus, load, page_text
    from fwq.kb import header
    pages = list(corpus(load()[0], cfg, 0).values())[:limit or None]
    (d / "input").mkdir(parents=True, exist_ok=True)
    rows = [{"id": p["id"], "title": p["id"], "page": header(p), "text": page_text(p)} for p in pages]
    (d / "input/pages.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    shutil.copy(ROOT / "configs/ms_graphrag.yaml", d / "settings.yaml")
    print(len(rows), "pages")


def serve_embeddings():
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from fwq.kb import _embed
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            xs = [body["input"]] if isinstance(body["input"], str) else body["input"]
            with lock:
                v = _embed(xs, "BAAI/bge-small-en-v1.5")
            out = json.dumps({"object": "list", "model": body["model"], "usage": {"prompt_tokens": 0, "total_tokens": 0},
                              "data": [{"object": "embedding", "index": i, "embedding": x.tolist()} for i, x in enumerate(v)]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass
    print("ready", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 18020), H).serve_forever()


def contexts(cfg, d):
    """Official local search, stopped after it has built the context for each question."""
    import pandas as pd
    from graphrag.config.embeddings import entity_description_embedding
    from graphrag.config.load_config import load_config
    from graphrag.query.factory import get_local_search_engine
    from graphrag.query.indexer_adapters import (read_indexer_entities, read_indexer_relationships, read_indexer_reports,
                                                 read_indexer_text_units)
    from graphrag.utils.api import get_embedding_store
    level = 2  # default of `graphrag query`
    conf = load_config(d)
    t = {n: pd.read_parquet(d / f"output/{n}.parquet") for n in ("entities", "communities", "community_reports", "text_units", "relationships")}
    print({k: len(v) for k, v in t.items()})
    engine = get_local_search_engine(
        config=conf, reports=read_indexer_reports(t["community_reports"], t["communities"], level),
        text_units=read_indexer_text_units(t["text_units"]), entities=read_indexer_entities(t["entities"], t["communities"], level),
        relationships=read_indexer_relationships(t["relationships"]), covariates={"claims": []}, response_type="multiple paragraphs",
        description_embedding_store=get_embedding_store(config=conf.vector_store, embedding_name=entity_description_embedding))
    qs = [json.loads(x) for x in (ROOT / f"data/questions/{cfg['name']}.jsonl").read_text(encoding="utf-8").splitlines()]
    out = {}
    for q in qs:
        r = engine.context_builder.build_context(query=q["question"], conversation_history=None, **engine.context_builder_params)
        out[q["question"]] = r.context_chunks if isinstance(r.context_chunks, str) else "\n\n".join(r.context_chunks)
    p = ROOT / f"data/cache/ms_contexts_{cfg['name']}.json"
    p.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(len(out), "contexts, mean characters", sum(map(len, out.values())) // len(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["input", "embed", "contexts"])
    ap.add_argument("--config", default="configs/test.json")
    ap.add_argument("--dir", type=Path)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    c = json.loads((ROOT / a.config).read_text(encoding="utf-8"))
    if a.cmd == "input":
        make_input(c, a.dir, a.limit)
    elif a.cmd == "embed":
        serve_embeddings()
    else:
        contexts(c, a.dir.resolve())
