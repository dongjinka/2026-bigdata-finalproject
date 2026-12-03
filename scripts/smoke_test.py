"""환경 점검: Spark 로컬 실행 + pandas UDF(Arrow) + FLAC 디코딩."""
import io, os, numpy as np, soundfile as sf, pandas as pd
from pyspark.sql import SparkSession, functions as F, types as T

spark = (SparkSession.builder.master("local[*]").appName("smoke")
         .config("spark.driver.memory", "8g")
         .config("spark.sql.execution.arrow.pyspark.enabled", "true")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
print("Spark", spark.version, "| cores:", spark.sparkContext.defaultParallelism)

# 1초짜리 합성 사인파를 FLAC 바이트로 만들어 UDF에서 디코딩
sr = 16000
buf = io.BytesIO(); sf.write(buf, 0.1*np.sin(2*np.pi*440*np.arange(sr)/sr), sr, format="FLAC")
df = spark.createDataFrame([(i, buf.getvalue()) for i in range(100)], "id int, content binary")

@F.pandas_udf(T.DoubleType())
def duration(content: pd.Series) -> pd.Series:
    return content.map(lambda b: sf.info(io.BytesIO(b)).duration)

print(df.select(duration("content").alias("d")).agg(F.sum("d")).first())
spark.stop()
