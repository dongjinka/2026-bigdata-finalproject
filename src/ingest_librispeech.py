"""LibriSpeech FLAC(발화당 파일 1개, 수십만 개) → Parquet 오디오 샤드.

작은 파일 문제 대응:
  - binaryFile 소스로 읽되 maxPartitionBytes/openCostInBytes를 조정해
    입력 파티션 하나에 ~target MB 분량의 파일을 담음 → 셔플 없이 파티션 1개 = 출력 파일 1개.
  - 이후 단계는 수십만 개 파일 대신 수백 개 Parquet 샤드만 읽음.

사용 예:
  python src/ingest_librispeech.py --subsets dev-clean
  python src/ingest_librispeech.py --subsets train-clean-100 train-clean-360 --target-mb 128
"""
import argparse
import os

from pyspark.sql import functions as F

from common import DATA, dir_size, get_spark, timed

p = argparse.ArgumentParser()
p.add_argument("--subsets", nargs="+", required=True)
p.add_argument("--src", default=os.path.join(DATA, "raw", "LibriSpeech"))
p.add_argument("--out", default=os.path.join(DATA, "parquet", "audio"))
p.add_argument("--target-mb", type=int, default=128, help="출력 Parquet 파일 하나의 목표 크기")
p.add_argument("--open-cost-kb", type=int, default=64, help="spark.sql.files.openCostInBytes (기본 4MB는 작은 파일에 과대)")
p.add_argument("--master", default=None)
a = p.parse_args()

spark = get_spark("ingest-librispeech", a.master,
                  spark__sql__files__maxPartitionBytes=f"{a.target_mb}m",
                  spark__sql__files__openCostInBytes=f"{a.open_cost_kb}k")

for subset in a.subsets:
    src = os.path.join(a.src, subset)
    with timed(spark, "ingest", dataset="librispeech", subset=subset,
               input_bytes=dir_size(src), target_mb=a.target_mb, open_cost_kb=a.open_cost_kb) as rec:
        audio = (spark.read.format("binaryFile")
                 .option("pathGlobFilter", "*.flac")
                 .option("recursiveFileLookup", "true")
                 .load(src))
        rec["input_partitions"] = audio.rdd.getNumPartitions()

        utt = F.regexp_extract("path", r"/(\d+-\d+-\d+)\.flac$", 1)
        audio = audio.select(
            F.lit("librispeech").alias("dataset"),
            F.lit(subset).alias("subset"),
            utt.alias("utt_id"),
            F.split(utt, "-")[0].alias("speaker_id"),
            F.lit("flac").alias("format"),
            F.col("length").alias("n_bytes"),
            F.col("content").alias("audio"),
        )

        # 전사(transcript): 챕터마다 <spk>-<chap>.trans.txt, 한 줄 = "<utt_id> <TEXT>"
        trans = (spark.read.option("recursiveFileLookup", "true")
                 .option("pathGlobFilter", "*.trans.txt").text(src)
                 .select(F.split("value", " ", 2).alias("s"))
                 .select(F.col("s")[0].alias("utt_id"), F.col("s")[1].alias("text")))

        # 전사 테이블은 작으므로 broadcast join → 오디오 바이트는 셔플되지 않음
        out = (audio.join(F.broadcast(trans), "utt_id", "left")
               .select("dataset", "subset", "utt_id", "speaker_id", "format", "n_bytes", "audio", "text",
                       F.lit("en").alias("lang"),            # 데이터셋 간 공통 스키마
                       F.lit(None).cast("double").alias("src_duration"),
                       F.lit(None).cast("double").alias("src_dnsmos")))
        (out.write.mode("overwrite")
         .option("partitionOverwriteMode", "dynamic")
         .partitionBy("dataset", "subset").parquet(a.out))

        part_dir = os.path.join(a.out, "dataset=librispeech", f"subset={subset}")
        rec["rows"] = spark.read.parquet(part_dir).count()
        rec["output_files"] = len([f for f in os.listdir(part_dir) if f.endswith(".parquet")])
        rec["output_bytes"] = dir_size(part_dir)

spark.stop()
