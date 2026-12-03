"""Emilia 샤드 다운로드 (gated: 사전에 `hf auth login` 필요).

사용 예:
  python scripts/download_emilia.py --lang KO              # Emilia/KO 전체 (약 5GB)
  python scripts/download_emilia.py --lang EN --shards 30  # Emilia/EN 앞 30개 샤드 (약 30GB)
"""
import argparse, os, shutil, time
from huggingface_hub import HfApi, hf_hub_download

REPO = "amphion/Emilia-Dataset"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "raw", "emilia")

p = argparse.ArgumentParser()
p.add_argument("--lang", required=True)
p.add_argument("--subset", default="Emilia", choices=["Emilia", "Emilia-YODAS"])
p.add_argument("--shards", type=int, default=None, help="앞에서부터 N개 샤드만")
p.add_argument("--min-free-gb", type=float, default=20, help="디스크 여유가 이보다 적으면 중단")
a = p.parse_args()

files = sorted(f.path for f in HfApi().list_repo_tree(REPO, repo_type="dataset", path_in_repo=f"{a.subset}/{a.lang}")
               if f.path.endswith(".tar"))
files = files[: a.shards] if a.shards else files
print(f"{len(files)} shards -> {OUT}", flush=True)
for i, f in enumerate(files, 1):
    dst = os.path.join(OUT, f)
    if os.path.exists(dst):
        continue
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < a.min_free_gb:
        print(f"STOP: free disk {free:.1f}GB < {a.min_free_gb}GB", flush=True); break
    t = time.time()
    hf_hub_download(REPO, f, repo_type="dataset", local_dir=OUT)
    print(f"[{i}/{len(files)}] {f} {os.path.getsize(dst)/1e9:.2f}GB {time.time()-t:.0f}s", flush=True)
