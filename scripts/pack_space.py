#!/usr/bin/env python3
"""Derlenen canli benchmark sonuclarini ve grafikleri Hugging Face Static Space (space/) altina app.js semasiyla birebir uyumlu paketler."""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/Users/goktugozkan/.gemini/antigravity/scratch/bilge-clinical-eval")
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "results"
SPACE_DIR = ROOT / "space"
CHARTS_DIR = SPACE_DIR / "charts"

MODEL_ORDER = [
    "Bilge-embedding-1B",
    "Bilge-embedding-1B (no-prompt)",
    "BAAI/bge-m3",
    "intfloat/multilingual-e5-large",
    "ytu-ce-cosmos/turkish-e5-large",
]


def main():
    medtok_raw = json.loads((RES_DIR / "medtok_results.json").read_text(encoding="utf-8"))
    clinrag_raw = json.loads((RES_DIR / "clinrag_results.json").read_text(encoding="utf-8"))
    bench = json.loads((DATA_DIR / "tr_clinrag_bench.json").read_text(encoding="utf-8"))

    # Transform medtok.tokenizers dict -> list expected by app.js
    tok_list = []
    for name, entry in medtok_raw.get("tokenizers", {}).items():
        if entry.get("status") != "ok":
            continue
        cats = {
            k: v.get("tokens_per_word")
            for k, v in entry.get("subsets", {}).items()
            if isinstance(v, dict)
        }
        terms_map = {
            t: v.get("tokens", [])
            for t, v in entry.get("term_splits", {}).items()
        }
        tok_list.append({
            "name": name,
            "status": "ok",
            "source": entry.get("source"),
            "categories": cats,
            "terms": terms_map,
            "subsets": entry.get("subsets", {}),
        })

    # Transform clinrag.models dict -> ordered list + per_query dict keyed by query_id
    raw_models = clinrag_raw.get("models", {})
    ordered_names = [n for n in MODEL_ORDER if n in raw_models] + [
        n for n in raw_models if n not in MODEL_ORDER
    ]
    model_list = []
    for name in ordered_names:
        m = dict(raw_models[name])
        pq_list = m.get("per_query", [])
        pq_map = {item["query_id"]: item for item in pq_list} if isinstance(pq_list, list) else pq_list
        m["name"] = name
        m["per_query"] = pq_map
        model_list.append(m)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "medtok": {
            "subset_order": medtok_raw.get("subset_order", []),
            "terms": medtok_raw.get("terms", []),
            "tokenizers": tok_list,
        },
        "clinrag": {
            "models": model_list,
            "comparisons": clinrag_raw.get("comparisons", {}),
        },
        "passages_map": {p["id"]: p for p in bench["passages"]},
        "queries": bench["queries"],
    }

    SPACE_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    (SPACE_DIR / "data.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    copied = []
    for png in sorted(RES_DIR.glob("chart_*.png")):
        shutil.copy2(png, CHARTS_DIR / png.name)
        copied.append(png.name)

    print(f"SPACE_PACKED_OK: {len(model_list)} models, {len(tok_list)} tokenizers, {len(copied)} charts ({copied})")


if __name__ == "__main__":
    main()
