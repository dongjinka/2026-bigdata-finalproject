#!/usr/bin/env bash
# 사용법: bash scripts/download_librispeech.sh dev-clean train-clean-100 ...
# 압축파일을 디스크에 남기지 않고 스트리밍으로 해제 (용량 절약)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/data/raw"; mkdir -p "$OUT"
for s in "$@"; do
  if [ -d "$OUT/LibriSpeech/$s" ] && [ -f "$OUT/LibriSpeech/.done_$s" ]; then echo "skip $s"; continue; fi
  echo "[$(date +%T)] downloading $s"
  wget -qO- "https://www.openslr.org/resources/12/$s.tar.gz" | tar xz -C "$OUT"
  touch "$OUT/LibriSpeech/.done_$s"
  echo "[$(date +%T)] done $s ($(du -sh "$OUT/LibriSpeech/$s" | cut -f1))"
done
