#!/usr/bin/env python3
"""Tek komutla GitHub reposu + HF Static Space yayini (varsayilan --dry-run; --execute ile calisir)."""
import argparse
import subprocess
from pathlib import Path

ROOT = Path("/Users/goktugozkan/.gemini/antigravity/scratch/bilge-clinical-eval")
SPACE_DIR = ROOT / "space"
REPO_NAME = "goktugozkanmd/bilge-clinical-eval"
SPACE_NAME = "goktugozkanmd/bilge-klinik-degerlendirme"


def run(cmd, cwd=ROOT, dry=True):
    print("[DRY]" if dry else "[RUN]", " ".join(cmd))
    if not dry:
        subprocess.run(cmd, cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true", help="Gercek yayini baslat")
    args = ap.parse_args()
    dry = not args.execute

    # 1. Verify required artifacts exist
    req = [
        ROOT / "README.md",
        ROOT / "results" / "medtok_results.json",
        ROOT / "results" / "clinrag_results.json",
        ROOT / "results" / "chart_medtok_fertility.png",
        ROOT / "results" / "chart_clinrag_tracks.png",
        ROOT / "results" / "chart_hard_negative_safety.png",
        SPACE_DIR / "index.html",
        SPACE_DIR / "data.json",
    ]
    missing = [str(p) for p in req if not p.is_file()]
    if missing:
        raise SystemExit(f"Eksik dosyalar var, yayin engellendi: {missing}")

    # 2. Git commit & push to GitHub
    run(["git", "add", "."], dry=dry)
    run(["git", "commit", "-m", "Initial release: Independent clinical & tokenizer evaluation of BILGE LLM family"], dry=dry)
    run(["gh", "repo", "create", REPO_NAME, "--public", "--description",
         "Independent clinical pharmacovigilance retrieval & Turkish medical tokenizer evaluation of TUBITAK BILGEM BILGE LLM family (TR-ClinRAG-Bench & TR-MedTok-Audit)",
         "--source=.", "--remote=origin", "--push"], dry=dry)

    # 3. Deploy Hugging Face Static Space
    if dry:
        print(f"[DRY] HfApi.create_repo({SPACE_NAME}, repo_type='space', space_sdk='static', exist_ok=True)")
        print(f"[DRY] HfApi.upload_folder({SPACE_DIR} -> {SPACE_NAME})")
    else:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(SPACE_NAME, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(folder_path=str(SPACE_DIR), repo_id=SPACE_NAME, repo_type="space")
        print(f"HF_SPACE_LIVE: https://huggingface.co/spaces/{SPACE_NAME}")


if __name__ == "__main__":
    main()
