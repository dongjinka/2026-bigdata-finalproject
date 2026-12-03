# 2026-bigdata-finalproject

> Spark 기반 대규모 음성 학습 데이터 큐레이션 파이프라인 — 품질 태깅 · 중복/화자 편중 분석 · 합성음 탐지

빅데이터분산처리시스템 Final Project

## 환경
- Apple M4 Pro (12 cores, 24GB), macOS
- OpenJDK 17 (Homebrew), Python 3.12 (uv venv), PySpark 4.0.1

## 시작하기
```bash
source env.sh                       # JAVA_HOME, venv, Spark 임시 디렉터리 설정
python scripts/smoke_test.py        # 환경 점검
bash scripts/download_librispeech.sh dev-clean train-clean-100
```

## 구조
```
src/        파이프라인 코드 (품질 태깅, 중복/화자 분석, 합성음 탐지)
scripts/    다운로드·실험 실행 스크립트
results/    측정 결과(metrics) 및 그래프(figures)
data/       원본·Parquet·Spark 임시 파일 (git 제외)
```
