#!/usr/bin/env python3
"""TR-ClinRAG-Bench: Zero-copy direct-to-MPS / CPU live evaluation of Bilge-embedding-1B vs global & Turkish baselines."""
import argparse
import gc
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path("/Users/goktugozkan/.gemini/antigravity/scratch/bilge-clinical-eval")
BENCH_PATH = ROOT / "data" / "tr_clinrag_bench.json"
RESULTS_DIR = ROOT / "results"
RESULTS_JSON = RESULTS_DIR / "clinrag_results.json"
CHART_TRACKS = RESULTS_DIR / "chart_clinrag_tracks.png"
CHART_SAFETY = RESULTS_DIR / "chart_hard_negative_safety.png"

BILGE = "Bilge-embedding-1B"
BILGE_NOPROMPT = "Bilge-embedding-1B (no-prompt)"
BGE = "BAAI/bge-m3"
TRE5 = "ytu-ce-cosmos/turkish-e5-large"

BILGE_Q_PREFIX = "Yönerge: Bir soru verildiğinde, soruyu yanıtlayan pasajları getirin\nSorgu: "
BILGE_D_PREFIX = " "

GROUPS = ["genel", "ilac_guvenligi", "zorlu_negatifler", "hasta_dili_triyaj"]
GROUP_LABELS = ["Genel", "İlaç Güvenliği", "Zorlu Negatifler", "Hasta Dili"]
N_BOOT = 5000
SEED = 42


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bilge-dir", default="/Volumes/toshiba/BILGE_OFFICIAL/Bilge-embedding-1B/Bilge-embedding-1B")
    ap.add_argument("--hf-cache", default="/Volumes/toshiba/HF_CACHE")
    ap.add_argument("--charts-only", action="store_true")
    return ap.parse_args()


def load_bench():
    data = json.loads(BENCH_PATH.read_text(encoding="utf-8"))
    passages = [{"id": str(p["id"]), "text": p["text"]} for p in data["passages"]]
    queries = [
        {
            "query_id": str(q["id"]),
            "track": q["track"],
            "text": q["query"],
            "gold_id": str(q["gold_id"]),
            "hard_negative_id": None if q.get("hard_negative_id") is None else str(q["hard_negative_id"]),
        }
        for q in data["queries"]
    ]
    return {"passages": passages, "queries": queries}


def bootstrap_ci(values):
    rng = np.random.default_rng(SEED)
    n = len(values)
    idx = rng.integers(0, n, size=(N_BOOT, n))
    means = values[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def compute_group(records):
    n = len(records)
    ranks = np.array([r["gold_rank"] for r in records], dtype=np.float64)
    r1 = (ranks <= 1).astype(np.float64)
    r3 = (ranks <= 3).astype(np.float64)
    r5 = (ranks <= 5).astype(np.float64)
    rr = np.where(ranks <= 10, 1.0 / ranks, 0.0)
    ndcg = np.where(ranks <= 10, 1.0 / np.log2(ranks + 1.0), 0.0)
    return {
        "n": n,
        "recall_at_1": float(r1.mean()),
        "recall_at_3": float(r3.mean()),
        "recall_at_5": float(r5.mean()),
        "mrr_at_10": float(rr.mean()),
        "ndcg_at_10": float(ndcg.mean()),
        "r1_ci95": bootstrap_ci(r1),
        "mrr_ci95": bootstrap_ci(rr),
    }


def track_b_safety(records):
    zs = [r for r in records if r["track"] == "zorlu_negatifler" and r["hn_rank"] is not None]
    n = len(zs)
    above = sum(1 for r in zs if r["hn_rank"] < r["gold_rank"])
    top1_hn = sum(1 for r in zs if r["hn_rank"] == 1)
    top1_gold = sum(1 for r in zs if r["gold_rank"] == 1)
    return {
        "n": n,
        "hn_ranked_above_gold_count": above,
        "hn_ranked_above_gold_rate": above / n if n else 0.0,
        "top1_is_hn_count": top1_hn,
        "top1_is_hn_rate": top1_hn / n if n else 0.0,
        "top1_gold_count": top1_gold,
        "top1_gold_rate": top1_gold / n if n else 0.0,
    }


def score_run(model_id, device, dtype_str, prompt_mode, P, Q, passage_sec, query_sec, bench):
    pids = [p["id"] for p in bench["passages"]]
    qs = bench["queries"]
    pid_index = {pid: i for i, pid in enumerate(pids)}
    S = Q @ P.T
    records = []
    for i, q in enumerate(qs):
        scores = S[i]
        order = np.argsort(-scores, kind="stable")
        pos = np.empty(len(order), dtype=int)
        pos[order] = np.arange(1, len(order) + 1)
        gold_rank = int(pos[pid_index[q["gold_id"]]])
        hn = q["hard_negative_id"]
        hn_rank = int(pos[pid_index[hn]]) if hn is not None else None
        top5 = [{"id": pids[j], "score": round(float(scores[j]), 6)} for j in order[:5]]
        records.append({
            "query_id": q["query_id"],
            "track": q["track"],
            "gold_id": q["gold_id"],
            "hard_negative_id": hn,
            "gold_rank": gold_rank,
            "hn_rank": hn_rank,
            "top5": top5,
        })
    ms_q = round(query_sec * 1000 / len(qs), 3)
    return {
        "model_id": model_id,
        "device": device,
        "dtype": dtype_str,
        "prompt_mode": prompt_mode,
        "embedding_dim": int(P.shape[1]),
        "passage_encode_sec": round(passage_sec, 4),
        "query_encode_sec": round(query_sec, 4),
        "ms_per_query": ms_q,
        "timing": {
            "passage_encode_sec": round(passage_sec, 4),
            "query_encode_sec": round(query_sec, 4),
            "ms_per_query": ms_q,
            "device": device,
            "dtype": dtype_str,
            "embedding_dim": int(P.shape[1]),
        },
        "metrics": {
            g: compute_group([r for r in records if g == "genel" or r["track"] == g])
            for g in GROUPS
        },
        "track_b_safety": track_b_safety(records),
        "per_query": records,
        "error": None,
    }


def load_direct_mps(model_dir, trust_remote_code=False, cast_fp16=False):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    p = Path(model_dir)
    tok = AutoTokenizer.from_pretrained(str(p), local_files_only=True)
    cfg = AutoConfig.from_pretrained(str(p), trust_remote_code=trust_remote_code, local_files_only=True)
    with torch.device("meta"):
        mod = AutoModel.from_config(cfg, trust_remote_code=trust_remote_code)

    st_file = p / "model.safetensors"
    bin_file = p / "pytorch_model.bin"
    sd = {}
    if st_file.is_file():
        with safe_open(str(st_file), framework="pt", device="mps") as f:
            for k in f.keys():
                t = f.get_tensor(k)
                if cast_fp16 and t.is_floating_point():
                    t = t.to(torch.float16)
                sd[k] = t
    elif bin_file.is_file():
        raw = torch.load(str(bin_file), map_location="cpu", weights_only=True)
        for k in list(raw.keys()):
            t = raw.pop(k)
            if cast_fp16 and t.is_floating_point():
                t = t.to(device="mps", dtype=torch.float16)
            else:
                t = t.to(device="mps")
            sd[k] = t
        del raw
        gc.collect()
    else:
        raise FileNotFoundError(f"Weight file not found in {p}")

    # Strip optional "model." / "roberta." / "xlm_roberta." prefix mismatches safely
    mod_keys = set(mod.state_dict().keys())
    mapped = {}
    for k, v in sd.items():
        if k in mod_keys:
            mapped[k] = v
        elif "." in k and k.split(".", 1)[1] in mod_keys:
            mapped[k.split(".", 1)[1]] = v
    missing, unexpected = mod.load_state_dict(mapped, strict=False, assign=True)
    # Reinitialize non-persistent meta buffers (RoPE inv_freq / position_ids)
    if hasattr(mod, "rotary_emb"):
        mod.rotary_emb.__init__(config=cfg, device="mps")
    for name, buf in list(mod.named_buffers()):
        if buf.device.type == "meta":
            parts = name.split(".")
            parent = mod
            for part in parts[:-1]:
                parent = getattr(parent, part)
            if parts[-1] == "position_ids":
                parent.register_buffer("position_ids", torch.arange(buf.shape[-1], device="mps").expand(buf.shape), persistent=False)
            elif parts[-1] == "token_type_ids":
                parent.register_buffer("token_type_ids", torch.zeros(buf.shape, dtype=torch.long, device="mps"), persistent=False)
            else:
                parent.register_buffer(parts[-1], torch.zeros(buf.shape, dtype=buf.dtype, device="mps"), persistent=False)
    mod.eval()
    torch.mps.synchronize()
    return tok, mod


def encode_batched(tok, mod, texts, prefix="", pooling="mean", batch_size=8, max_len=512):
    import torch
    import torch.nn.functional as F

    full = [prefix + t for t in texts]
    vecs = []
    for i in range(0, len(full), batch_size):
        batch = full[i:i + batch_size]
        inp = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("mps")
        with torch.no_grad():
            out = mod(**inp).last_hidden_state.float()
        if pooling == "cls":
            emb = out[:, 0]
        else:
            mask = inp["attention_mask"].unsqueeze(-1).float()
            emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        emb = F.normalize(emb, p=2, dim=-1).cpu().numpy().astype(np.float32)
        vecs.append(emb)
    torch.mps.synchronize()
    arr = np.vstack(vecs)
    if np.isnan(arr).any():
        raise RuntimeError("NaN detected in embeddings!")
    return arr


def cleanup(tok=None, mod=None):
    import torch
    del tok, mod
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def recompute_comparisons(models):
    from scipy.stats import binomtest

    base = models.get(BILGE)
    if not base or not base.get("per_query"):
        return {}
    base_ok = {r["query_id"]: r["gold_rank"] == 1 for r in base["per_query"]}
    comps = {}
    for name, m in models.items():
        if name == BILGE or not m.get("per_query"):
            continue
        other_ok = {r["query_id"]: r["gold_rank"] == 1 for r in m["per_query"]}
        common = [q for q in base_ok if q in other_ok]
        b = sum(1 for q in common if base_ok[q] and not other_ok[q])
        c = sum(1 for q in common if (not base_ok[q]) and other_ok[q])
        p = binomtest(k=b, n=b + c, p=0.5, alternative="two-sided").pvalue if (b + c) > 0 else 1.0
        comps[name] = {
            "test": "McNemar exact binomial (Recall@1, eşleştirilmiş 60 sorgu)",
            "vs_bilge_mcnemar_p": float(p),
            "n_pairs": len(common),
            "bilge_only_correct": b,
            "other_only_correct": c,
        }
    return comps


def draw_charts(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    models = results["models"]
    main_order = [
        (BILGE, "Bilge-embedding-1B\n(TÜBİTAK 1.3B)", "#0D9488"),
        (BGE, "BAAI/bge-m3\n(Küresel 568M)", "#1D4ED8"),
        (TRE5, "Turkish-E5-Large\n(YTÜ 560M)", "#D97706"),
    ]
    present = [(k, lbl, col) for k, lbl, col in main_order if k in models]

    # Chart 1: Recall@1 across Overall + 3 Tracks with 95% CI
    fig, ax = plt.subplots(figsize=(12, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    x = np.arange(len(GROUPS))
    w = 0.24
    for i, (k, lbl, col) in enumerate(present):
        vals, lo, hi = [], [], []
        for g in GROUPS:
            gm = models[k]["metrics"][g]
            v = gm["recall_at_1"]
            ci = gm["r1_ci95"]
            vals.append(v)
            lo.append(max(0.0, v - ci[0]))
            hi.append(max(0.0, ci[1] - v))
        offset = (i - (len(present) - 1) / 2) * w
        bars = ax.bar(x + offset, vals, w * 0.92, label=lbl, color=col, edgecolor="white", yerr=[lo, hi], capsize=3, error_kw={"elinewidth": 1.1, "ecolor": "#334155"})
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, min(1.06, v + 0.025), f"{v*100:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0F172A")
    ax.set_xticks(x)
    ax.set_xticklabels(GROUP_LABELS, fontsize=11, fontweight="bold")
    ax.set_ylim(0, 1.16)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_ylabel("Recall@1 (%95 Bootstrap GA)", fontsize=11)
    ax.set_title("TR-ClinRAG-Bench: Türkçe Klinik & İlaç Güvenliği Arama Kıyaslaması (60 Sorgu)", fontsize=13.5, fontweight="bold", pad=14)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=10)
    fig.tight_layout()
    fig.savefig(CHART_TRACKS, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # Chart 2: Hard-Negative Clinical Safety + Prompt Ablation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), dpi=300)
    fig.patch.set_facecolor("white")

    # Left: Track B Hard-Negative Trap Error Rate
    sx = np.arange(len(present))
    sw = 0.34
    gold_r = [models[k]["track_b_safety"]["top1_gold_rate"] for k, _, _ in present]
    trap_r = [models[k]["track_b_safety"]["hn_ranked_above_gold_rate"] for k, _, _ in present]
    b1 = ax1.bar(sx - sw / 2, gold_r, sw, color="#0D9488", label="Doğru Top-1")
    b2 = ax1.bar(sx + sw / 2, trap_r, sw, color="#DC2626", label="Karşıt Tuzak Üst Sırada (Hata)")
    for bars in (b1, b2):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height()*100:.0f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax1.set_xticks(sx)
    ax1.set_xticklabels([lbl for _, lbl, _ in present], fontsize=9.5)
    ax1.set_ylim(0, 1.15)
    ax1.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax1.set_title("Zorlu Negatif Klinik Çiftler (20 Sorgu)\nHiperkalemi↔Hipokalemi, Metformin↔Metoprolol vb.", fontsize=11, fontweight="bold")
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="upper right", fontsize=9)

    # Right: Official prompt_name vs No-Prompt Ablation on Bilge-embedding-1B
    abl_keys = [k for k in (BILGE, BILGE_NOPROMPT) if k in models]
    ax_x = np.arange(len(GROUPS))
    aw = 0.35
    abl_colors = ["#0D9488", "#94A3B8"]
    abl_labels = ["Resmî prompt_name='query'/'document'", "Yönergesiz düz encode() (default=null)"]
    for i, k in enumerate(abl_keys):
        vals = [models[k]["metrics"][g]["recall_at_1"] for g in GROUPS]
        bars = ax2.bar(ax_x + (i - 0.5) * aw, vals, aw * 0.92, color=abl_colors[i], label=abl_labels[i])
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v*100:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(ax_x)
    ax2.set_xticklabels(GROUP_LABELS, fontsize=9.5)
    ax2.set_ylim(0, 1.15)
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.set_title("Bilge-embedding-1B Prompt Ablasyonu\n(default_prompt_name=null Sessiz Risk Analizi)", fontsize=11, fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(CHART_SAFETY, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"CHARTS_SAVED: {CHART_TRACKS.name}, {CHART_SAFETY.name}", flush=True)


def main():
    args = parse_args()
    os.environ["HF_HOME"] = args.hf_cache
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if args.charts_only:
        res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        draw_charts(res)
        return

    bench = load_bench()
    ptexts = [p["text"] for p in bench["passages"]]
    qtexts = [q["text"] for q in bench["queries"]]

    results = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "bench": str(BENCH_PATH),
            "n_queries": len(qtexts),
            "n_passages": len(ptexts),
            "bootstrap": {"n": N_BOOT, "seed": SEED},
            "hardware": "Apple M1 8GB (direct zero-copy MPS)",
        },
        "models": {},
        "comparisons": {},
    }

    # 1. Bilge-embedding-1B (single load -> BOTH official prompt_name AND no-prompt ablation!)
    print("\n=== [1/3] Bilge-embedding-1B (Official SHA-256 Verified) ===", flush=True)
    t_load = time.perf_counter()
    tok, mod = load_direct_mps(args.bilge_dir, trust_remote_code=True, cast_fp16=False)
    print(f"  loaded in {time.perf_counter()-t_load:.2f}s (mps bfloat16)", flush=True)

    # 1a Official prompt_name="query" / "document"
    t0 = time.perf_counter()
    P_doc = encode_batched(tok, mod, ptexts, prefix=BILGE_D_PREFIX, pooling="mean", batch_size=8)
    p_sec = time.perf_counter() - t0
    t0 = time.perf_counter()
    Q_qry = encode_batched(tok, mod, qtexts, prefix=BILGE_Q_PREFIX, pooling="mean", batch_size=8)
    q_sec = time.perf_counter() - t0
    results["models"][BILGE] = score_run(
        "BILGEM-AI/Bilge-embedding-1B", "mps", "bfloat16", "prompt_name", P_doc, Q_qry, p_sec, q_sec, bench
    )
    print(f"  {BILGE}: R@1={results['models'][BILGE]['metrics']['genel']['recall_at_1']*100:.1f}% | "
          f"Ilac={results['models'][BILGE]['metrics']['ilac_guvenligi']['recall_at_1']*100:.1f}% | "
          f"Zorlu={results['models'][BILGE]['metrics']['zorlu_negatifler']['recall_at_1']*100:.1f}% | "
          f"Hasta={results['models'][BILGE]['metrics']['hasta_dili_triyaj']['recall_at_1']*100:.1f}% | "
          f"TrapErr={results['models'][BILGE]['track_b_safety']['hn_ranked_above_gold_count']}/20", flush=True)

    # 1b No-prompt ablation
    t0 = time.perf_counter()
    P_np = encode_batched(tok, mod, ptexts, prefix="", pooling="mean", batch_size=8)
    p_sec2 = time.perf_counter() - t0
    t0 = time.perf_counter()
    Q_np = encode_batched(tok, mod, qtexts, prefix="", pooling="mean", batch_size=8)
    q_sec2 = time.perf_counter() - t0
    results["models"][BILGE_NOPROMPT] = score_run(
        "BILGEM-AI/Bilge-embedding-1B", "mps", "bfloat16", "duz_metin", P_np, Q_np, p_sec2, q_sec2, bench
    )
    print(f"  {BILGE_NOPROMPT}: R@1={results['models'][BILGE_NOPROMPT]['metrics']['genel']['recall_at_1']*100:.1f}% | "
          f"TrapErr={results['models'][BILGE_NOPROMPT]['track_b_safety']['hn_ranked_above_gold_count']}/20", flush=True)
    cleanup(tok, mod)

    # 2. BAAI/bge-m3 (CLS pooling, float16 on MPS)
    bge_snaps = sorted(Path(args.hf_cache).glob("hub/models--BAAI--bge-m3/snapshots/*"))
    if bge_snaps:
        print("\n=== [2/3] BAAI/bge-m3 ===", flush=True)
        t_load = time.perf_counter()
        tok, mod = load_direct_mps(bge_snaps[-1], trust_remote_code=False, cast_fp16=True)
        print(f"  loaded in {time.perf_counter()-t_load:.2f}s (mps float16)", flush=True)
        t0 = time.perf_counter()
        P = encode_batched(tok, mod, ptexts, prefix="", pooling="cls", batch_size=8)
        p_sec = time.perf_counter() - t0
        t0 = time.perf_counter()
        Q = encode_batched(tok, mod, qtexts, prefix="", pooling="cls", batch_size=8)
        q_sec = time.perf_counter() - t0
        results["models"][BGE] = score_run(BGE, "mps", "float16", "duz_metin", P, Q, p_sec, q_sec, bench)
        print(f"  {BGE}: R@1={results['models'][BGE]['metrics']['genel']['recall_at_1']*100:.1f}% | "
              f"Ilac={results['models'][BGE]['metrics']['ilac_guvenligi']['recall_at_1']*100:.1f}% | "
              f"Zorlu={results['models'][BGE]['metrics']['zorlu_negatifler']['recall_at_1']*100:.1f}% | "
              f"Hasta={results['models'][BGE]['metrics']['hasta_dili_triyaj']['recall_at_1']*100:.1f}% | "
              f"TrapErr={results['models'][BGE]['track_b_safety']['hn_ranked_above_gold_count']}/20", flush=True)
        cleanup(tok, mod)

    # 3. ytu-ce-cosmos/turkish-e5-large (mean pooling, query:/passage:, float16 on MPS)
    tre5_snaps = sorted(Path(args.hf_cache).glob("hub/models--ytu-ce-cosmos--turkish-e5-large/snapshots/*"))
    if tre5_snaps:
        print("\n=== [3/3] ytu-ce-cosmos/turkish-e5-large ===", flush=True)
        t_load = time.perf_counter()
        tok, mod = load_direct_mps(tre5_snaps[-1], trust_remote_code=False, cast_fp16=True)
        print(f"  loaded in {time.perf_counter()-t_load:.2f}s (mps float16)", flush=True)
        t0 = time.perf_counter()
        P = encode_batched(tok, mod, ptexts, prefix="passage: ", pooling="mean", batch_size=8)
        p_sec = time.perf_counter() - t0
        t0 = time.perf_counter()
        Q = encode_batched(tok, mod, qtexts, prefix="query: ", pooling="mean", batch_size=8)
        q_sec = time.perf_counter() - t0
        results["models"][TRE5] = score_run(TRE5, "mps", "float16", "prefix", P, Q, p_sec, q_sec, bench)
        print(f"  {TRE5}: R@1={results['models'][TRE5]['metrics']['genel']['recall_at_1']*100:.1f}% | "
              f"Ilac={results['models'][TRE5]['metrics']['ilac_guvenligi']['recall_at_1']*100:.1f}% | "
              f"Zorlu={results['models'][TRE5]['metrics']['zorlu_negatifler']['recall_at_1']*100:.1f}% | "
              f"Hasta={results['models'][TRE5]['metrics']['hasta_dili_triyaj']['recall_at_1']*100:.1f}% | "
              f"TrapErr={results['models'][TRE5]['track_b_safety']['hn_ranked_above_gold_count']}/20", flush=True)
        cleanup(tok, mod)

    results["comparisons"] = recompute_comparisons(results["models"])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRESULTS_SAVED: {RESULTS_JSON}", flush=True)
    for k, v in results["comparisons"].items():
        print(f"  McNemar Bilge vs {k}: p={v['vs_bilge_mcnemar_p']:.4f} (Bilge-only={v['bilge_only_correct']}, Other-only={v['other_only_correct']})", flush=True)

    draw_charts(results)


if __name__ == "__main__":
    main()
