"""Parquet 오디오 샤드 → 샘플별 품질 지표 (오디오 바이트 없는 가벼운 Parquet).

사용 예:
  python src/quality_tagging.py                               # 전체
  python src/quality_tagging.py --where "subset='dev-clean'"
  python src/quality_tagging.py --udf python                  # pandas UDF(Arrow) vs 일반 Python UDF 비교용
  python src/quality_tagging.py --master "local[4]"           # 코어 수 확장성 실험용
"""
import argparse
import os

import pandas as pd
from pyspark.sql import functions as F

from common import DATA, ROOT, dir_size, get_spark, timed

p = argparse.ArgumentParser()
p.add_argument("--src", default=os.path.join(DATA, "parquet", "audio"))
p.add_argument("--out", default=os.path.join(DATA, "parquet", "quality"))
p.add_argument("--where", default=None, help="Spark SQL 필터 (예: \"dataset='emilia'\")")
p.add_argument("--fraction", type=float, default=None, help="데이터 크기 확장성 실험용 샘플링 비율")
p.add_argument("--udf", choices=["pandas", "python"], default="pandas")
p.add_argument("--master", default=None)
p.add_argument("--tag", default=None, help="실험 구분용 라벨 (metrics에 기록)")
a = p.parse_args()

spark = get_spark("quality-tagging", a.master)
spark.sparkContext.addPyFile(os.path.join(ROOT, "src", "audio_features.py"))  # executor에 모듈 배포
from audio_features import FEATURE_SCHEMA, compute  # noqa: E402

if a.udf == "pandas":
    @F.pandas_udf(FEATURE_SCHEMA)
    def features(audio: pd.Series) -> pd.DataFrame:
        return pd.DataFrame([compute(b) for b in audio])
else:
    features = F.udf(compute, FEATURE_SCHEMA)

df = spark.read.parquet(a.src)
if a.where:
    df = df.where(a.where)
if a.fraction:
    df = df.sample(fraction=a.fraction, seed=42)

with timed(spark, "quality_tagging", udf=a.udf, where=a.where, fraction=a.fraction, tag=a.tag,
           input_partitions=df.rdd.getNumPartitions()) as rec:
    out = (df.select("dataset", "subset", "utt_id", "speaker_id", "n_bytes", features("audio").alias("f"))
             .select("*", "f.*").drop("f"))
    (out.write.mode("overwrite").option("partitionOverwriteMode", "dynamic")
        .partitionBy("dataset", "subset").parquet(a.out))
    q = spark.read.parquet(a.out)
    if a.where:
        q = q.where(a.where)
    agg = q.agg(F.count("*").alias("rows"), F.sum("duration").alias("sec"), F.sum("n_bytes").alias("b")).first()
    rec.update(rows=agg["rows"], audio_hours=round((agg["sec"] or 0) / 3600, 2), input_bytes=agg["b"],
               output_bytes=dir_size(a.out))

spark.stop()
