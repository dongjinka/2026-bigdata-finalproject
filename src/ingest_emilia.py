"""Emilia tar 샤드(mp3 + json 쌍) → 공통 스키마 Parquet 오디오 샤드.

tar 파일 1개 = Spark task 1개 (mapInPandas). tar는 이미 ~수백 MB 단위로 묶여 있어
LibriSpeech처럼 작은 파일 문제가 없고, 디코딩 없이 바이트만 옮기므로 I/O 위주 단계.

사용 예:
  python src/ingest_emilia.py --lang KO
  python src/ingest_emilia.py --lang EN --subset-dir Emilia
"""
import argparse
import glob
import json
import os
import tarfile

import pandas as pd

from common import DATA, dir_size, get_spark, timed

AUDIO_SCHEMA = ("utt_id string, speaker_id string, format string, n_bytes long, audio binary, "
                "text string, lang string, src_duration double, src_dnsmos double")

p = argparse.ArgumentParser()
p.add_argument("--lang", required=True)
p.add_argument("--subset-dir", default="Emilia", choices=["Emilia", "Emilia-YODAS"])
p.add_argument("--src", default=os.path.join(DATA, "raw", "emilia"))
p.add_argument("--out", default=os.path.join(DATA, "parquet", "audio"))
p.add_argument("--batch-rows", type=int, default=256)
p.add_argument("--master", default=None)
a = p.parse_args()

tars = sorted(glob.glob(os.path.join(a.src, a.subset_dir, a.lang, "*.tar")))
assert tars, f"no tar files under {a.src}/{a.subset_dir}/{a.lang}"
subset = a.lang if a.subset_dir == "Emilia" else f"YODAS-{a.lang}"
BATCH = a.batch_rows


def read_tars(it):
    """파티션에 배정된 tar 경로들을 열어 (json, mp3) 쌍을 행으로 변환."""
    for pdf in it:
        for path in pdf["path"]:
            rows, meta, audio = [], {}, {}
            with tarfile.open(path) as tf:
                for m in tf:
                    if not m.isfile():
                        continue
                    key, ext = os.path.splitext(os.path.basename(m.name))
                    data = tf.extractfile(m).read()
                    (meta if ext == ".json" else audio)[key] = data
                    if key in meta and key in audio:          # 쌍이 완성되면 즉시 방출 → 메모리 절약
                        j, b = json.loads(meta.pop(key)), audio.pop(key)
                        rows.append((key, j.get("speaker"), "mp3",
                                     len(b), b, (j.get("text") or "").strip(), j.get("language"),
                                     j.get("duration"), j.get("dnsmos")))
                        if len(rows) >= BATCH:
                            yield pd.DataFrame(rows, columns=[c.split()[0] for c in AUDIO_SCHEMA.split(", ")])
                            rows = []
            if rows:
                yield pd.DataFrame(rows, columns=[c.split()[0] for c in AUDIO_SCHEMA.split(", ")])


spark = get_spark("ingest-emilia", a.master)
from pyspark.sql import functions as F  # noqa: E402

with timed(spark, "ingest", dataset="emilia", subset=subset, input_bytes=sum(map(os.path.getsize, tars)),
           input_files=len(tars)) as rec:
    paths = spark.createDataFrame([(t,) for t in tars], "path string").repartitionByRange(len(tars), "path")  # tar 1개 = 파티션 1개
    df = (paths.mapInPandas(read_tars, AUDIO_SCHEMA)
          .select(F.lit("emilia").alias("dataset"), F.lit(subset).alias("subset"), "*"))
    (df.write.mode("overwrite").option("partitionOverwriteMode", "dynamic")
       .partitionBy("dataset", "subset").parquet(a.out))
    part = os.path.join(a.out, "dataset=emilia", f"subset={subset}")
    rec["rows"] = spark.read.parquet(part).count()
    rec["output_files"] = len([f for f in os.listdir(part) if f.endswith(".parquet")])
    rec["output_bytes"] = dir_size(part)

spark.stop()
