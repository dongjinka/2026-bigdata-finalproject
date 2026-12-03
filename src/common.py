"""공통 유틸: SparkSession 생성, 실행 시간/설정 자동 기록."""
import json
import os
import platform
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime

from pyspark.sql import SparkSession

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
METRICS_FILE = os.path.join(ROOT, "results", "metrics", "runs.jsonl")


def _machine() -> str:
    """호스트명 대신 하드웨어 사양만 기록 (공개 저장소에 개인정보가 남지 않도록)."""
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    except OSError:
        cpu = platform.processor()
    return f"{cpu or platform.machine()} / {os.cpu_count()} cores / {platform.system()}"


MACHINE = _machine()


def get_spark(app: str, master: str | None = None, driver_memory: str = "12g", **conf) -> SparkSession:
    """로컬 Spark 세션. master는 인자 > SPARK_MASTER 환경변수 > local[*] 순."""
    master = master or os.environ.get("SPARK_MASTER", "local[*]")
    b = (SparkSession.builder.master(master).appName(app)
         .config("spark.driver.memory", driver_memory)
         .config("spark.sql.execution.arrow.pyspark.enabled", "true")
         # 오디오 바이트는 행당 수백 KB → 기본값(10000행)이면 Arrow 배치가 수 GB가 됨
         .config("spark.sql.execution.arrow.maxRecordsPerBatch", "64")
         .config("spark.sql.parquet.compression.codec", "zstd")
         .config("spark.ui.showConsoleProgress", "false")
         # 메모리 압박 시 간헐적으로 멈추는 태스크 대비: 느린 태스크를 다른 코어에서 복제 실행
         .config("spark.speculation", "true")
         .config("spark.speculation.multiplier", "4")
         .config("spark.speculation.quantile", "0.75"))
    for k, v in conf.items():
        b = b.config(k.replace("__", "."), v)
    spark = b.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def dir_size(path: str) -> int:
    total = 0
    for dp, _, fs in os.walk(path):
        total += sum(os.path.getsize(os.path.join(dp, f)) for f in fs)
    return total


@contextmanager
def timed(spark: SparkSession, stage: str, **info):
    """with timed(spark, "ingest", input=...) as rec: ... ; rec["rows"] = n
    블록 실행 시간을 측정해 Spark 설정과 함께 results/metrics/runs.jsonl에 한 줄로 추가."""
    sc = spark.sparkContext
    rec = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "stage": stage,
        "app": sc.appName,
        "master": sc.master,
        "parallelism": sc.defaultParallelism,
        "executor_cores": spark.conf.get("spark.executor.cores", None),
        "shuffle_partitions": spark.conf.get("spark.sql.shuffle.partitions"),
        "machine": MACHINE,
        **info,
    }
    t0 = time.perf_counter()
    try:
        yield rec
        rec["status"] = "ok"
    except Exception as e:
        rec["status"] = f"error: {type(e).__name__}"
        raise
    finally:
        rec["seconds"] = round(time.perf_counter() - t0, 3)
        os.makedirs(os.path.dirname(METRICS_FILE), exist_ok=True)
        with open(METRICS_FILE, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{stage}] {rec['seconds']:.1f}s  " +
              ", ".join(f"{k}={v}" for k, v in rec.items() if k not in ("time", "app", "machine", "stage", "seconds")))
