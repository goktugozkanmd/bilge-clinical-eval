import argparse
import json
import os
from pathlib import Path

CORPUS_PATH = Path("/Users/goktugozkan/.gemini/antigravity/scratch/bilge-clinical-eval/data/tr_medtok_corpus.json")
RESULTS_DIR = Path("/Users/goktugozkan/.gemini/antigravity/scratch/bilge-clinical-eval/results")
RESULTS_JSON = RESULTS_DIR / "medtok_results.json"
CHART_PATH = RESULTS_DIR / "chart_medtok_fertility.png"

SUBSETS = ["ilac_kub_kt", "klinik_epikriz", "tibbi_terimler", "hasta_dili", "genel_turkce"]
MEDICAL_SUBSETS = SUBSETS[:4]
AVG_KEY = "tibbi_ortalama"
SUBSET_LABELS = {
    "ilac_kub_kt": "İlaç KÜB/KT",
    "klinik_epikriz": "Klinik Epikriz",
    "tibbi_terimler": "Tıbbi Terimler",
    "hasta_dili": "Hasta Dili",
    "genel_turkce": "Genel Türkçe",
    AVG_KEY: "Tıbbi Ortalama",
}
GPT4_NAME = "GPT-4 (cl100k)"
TEXT_KEYS = ("text", "metin", "content", "sentence", "cumle")

TERMS = [
    "hiperkalemi",
    "nefrotoksisite",
    "rabdomiyoliz",
    "trombositopeni",
    "kontrendikasyon",
    "hiponatremi",
    "böbrek yetmezliğinde",
    "antikoagülasyon",
    "elektrokardiyografi",
    "agranülositoz",
    "laktik asidoz",
    "kreatinin klirensi",
]

TOKENIZERS = [
    ("Bilge-embedding-1B", "local"),
    ("Bilge-9B-base", "risorc/risorc-Bilge-9B-MLX-4bit"),
    ("Gemma-3 (Bilge-27B ailesi)", "unsloth/gemma-3-27b-it"),
    ("Qwen3-8B", "Qwen/Qwen3-8B-Base"),
    ("BGE-m3", "BAAI/bge-m3"),
    ("GPT-4o (o200k)", "tiktoken:o200k_base"),
    ("GPT-4 (cl100k)", "tiktoken:cl100k_base"),
]

COLORS = ["#0B3C5D", "#D9822B", "#2E7D32", "#C62828", "#6A1B9A", "#795548", "#00838F"]


def extract_texts(value):
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        for key in TEXT_KEYS:
            if isinstance(value.get(key), str):
                return [value[key]]
        for key in ("texts", "items", "sentences", "data"):
            if key in value:
                return extract_texts(value[key])
        return []
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(extract_texts(item))
        return out
    return []


def load_corpus(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    root = data.get("subsets", data) if isinstance(data, dict) else data
    if not isinstance(root, dict):
        raise ValueError("Korpus beklenen alt küme sözlüğü yapısında değil.")
    corpus = {}
    for name in SUBSETS:
        if name not in root:
            raise KeyError(f"Korpusta alt küme yok: {name} (mevcut: {list(root)})")
        texts = [t.strip() for t in extract_texts(root[name]) if t and t.strip()]
        if not texts:
            raise ValueError(f"Alt küme boş: {name}")
        corpus[name] = texts
    corpus[AVG_KEY] = [t for name in MEDICAL_SUBSETS for t in corpus[name]]
    return corpus


def hf_adapter(tok):
    def encode(text):
        return tok.encode(text, add_special_tokens=False)

    def decode_one(tid):
        piece = tok.decode([tid], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        if "\ufffd" in piece:
            raw = tok.convert_ids_to_tokens(tid)
            piece = raw.replace("▁", " ").replace("Ġ", " ")
        return piece.strip() or piece

    return encode, decode_one


def tiktoken_adapter(enc):
    def encode(text):
        return enc.encode(text, disallowed_special=())

    def decode_one(tid):
        return enc.decode_single_token_bytes(tid).decode("utf-8", errors="replace").strip()

    return encode, decode_one


def measure(encode, texts):
    words = chars = tokens = 0
    for t in texts:
        words += len(t.split())
        chars += len(t)
        tokens += len(encode(t))
    return {
        "total_words": words,
        "total_chars": chars,
        "total_tokens": tokens,
        "tokens_per_word": round(tokens / words, 4) if words else None,
        "chars_per_token": round(chars / tokens, 4) if tokens else None,
    }


def term_split(encode, decode_one, term):
    ids = encode(term)
    return {"parts": len(ids), "tokens": [decode_one(i) for i in ids]}


def fmt_num(value, spec):
    return format(value, spec) if value is not None else "-"


def draw_chart(tokenizer_results, plt, np):
    ok = [(n, e) for n, e in tokenizer_results.items() if e["status"] == "ok"]
    if not ok:
        print("Grafik çizilemedi: başarılı tokenizer yok.")
        return
    x = np.arange(len(SUBSETS))
    width = 0.8 / len(ok)
    fig, ax = plt.subplots(figsize=(15, 8), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    for i, (name, entry) in enumerate(ok):
        vals = [
            float("nan") if entry["subsets"][s]["tokens_per_word"] is None
            else entry["subsets"][s]["tokens_per_word"]
            for s in SUBSETS
        ]
        offset = (i - (len(ok) - 1) / 2) * width
        ax.bar(
            x + offset,
            vals,
            width=width * 0.9,
            label=name,
            color=COLORS[i % len(COLORS)],
            edgecolor="white",
            linewidth=0.5,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([SUBSET_LABELS[s] for s in SUBSETS], fontsize=12)
    ax.set_xlabel("Alt Küme", fontsize=13)
    ax.set_ylabel("Kelime Başına Token", fontsize=13)
    ax.set_title("Türkçe Tıbbi Metinlerde Tokenizer Verimliliği", fontsize=16, fontweight="bold", pad=16)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color="#999999")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(title="Tokenizer", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, fontsize=11)
    fig.savefig(CHART_PATH, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik kaydedildi: {CHART_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Türkçe tıbbi metinler için tokenizer karşılaştırması")
    parser.add_argument("--bilge-dir", required=True)
    parser.add_argument("--hf-cache", required=True)
    args = parser.parse_args()

    os.environ["HF_HOME"] = args.hf_cache
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import tiktoken
    from transformers import AutoTokenizer

    corpus = load_corpus(CORPUS_PATH)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer_results = {}
    for name, source in TOKENIZERS:
        entry = {"source": source, "status": "ok", "error": None, "subsets": {}, "term_splits": {}}
        tokenizer_results[name] = entry
        try:
            if source == "local":
                tokenizer_json = Path(args.bilge_dir) / "tokenizer.json"
                if not tokenizer_json.is_file():
                    entry.update(status="skipped", error=f"tokenizer.json bulunamadı: {tokenizer_json}")
                    continue
                encode, decode_one = hf_adapter(AutoTokenizer.from_pretrained(args.bilge_dir))
            elif source.startswith("tiktoken:"):
                encoding = tiktoken.get_encoding(source.split(":", 1)[1])
                encode, decode_one = tiktoken_adapter(encoding)
            else:
                encode, decode_one = hf_adapter(AutoTokenizer.from_pretrained(source))

            for key, texts in corpus.items():
                entry["subsets"][key] = measure(encode, texts)
            for term in TERMS:
                entry["term_splits"][term] = term_split(encode, decode_one, term)
        except Exception as exc:
            entry.update(status="error", error=f"{type(exc).__name__}: {exc}")
            entry["subsets"] = {}
            entry["term_splits"] = {}

    gpt4 = tokenizer_results.get(GPT4_NAME, {})
    gpt4_subsets = gpt4.get("subsets", {}) if gpt4.get("status") == "ok" else {}
    for entry in tokenizer_results.values():
        if entry["status"] != "ok":
            continue
        for key, metrics in entry["subsets"].items():
            base = gpt4_subsets.get(key, {}).get("total_tokens")
            metrics["savings_vs_gpt4_pct"] = (
                round((1 - metrics["total_tokens"] / base) * 100, 2) if base else None
            )

    output = {
        "input": str(CORPUS_PATH),
        "subset_order": SUBSETS + [AVG_KEY],
        "medical_subsets": MEDICAL_SUBSETS,
        "terms": TERMS,
        "tokenizers": tokenizer_results,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"Sonuçlar kaydedildi: {RESULTS_JSON}")

    columns = SUBSETS + [AVG_KEY]
    print("\nKelime Başına Token")
    print(f"{'Tokenizer':<30}" + "".join(f"{SUBSET_LABELS[c]:>18}" for c in columns))
    for name, entry in tokenizer_results.items():
        if entry["status"] != "ok":
            print(f"{name:<30} [{entry['status']}] {entry['error']}")
            continue
        row = f"{name:<30}"
        for c in columns:
            row += f"{fmt_num(entry['subsets'][c]['tokens_per_word'], '.3f'):>18}"
        print(row)

    print("\nTıbbi Ortalama: Toplam Token ve GPT-4 (cl100k)'e Göre Tasarruf")
    print(f"{'Tokenizer':<30}{'Toplam Token':>14}{'Tasarruf %':>14}")
    for name, entry in tokenizer_results.items():
        if entry["status"] != "ok":
            continue
        m = entry["subsets"][AVG_KEY]
        print(
            f"{name:<30}{m['total_tokens']:>14}"
            f"{fmt_num(m['savings_vs_gpt4_pct'], '+.2f'):>13}%"
        )

    draw_chart(tokenizer_results, plt, np)


if __name__ == "__main__":
    main()
