# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 1: Data Ingestion into Bronze Layer

# COMMAND ----------

# Install required libraries
%pip install requests tqdm

# COMMAND ----------

import requests
import zipfile
import os
from pyspark.sql.types import StructType, StructField, IntegerType, StringType, FloatType, TimestampType
from pyspark.sql.functions import col, from_unixtime

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.1: Download MovieLens 25M to DBFS

# COMMAND ----------

# Paths — use DBFS so all Spark workers can access the files
DBFS_DIR  = "/FileStore/movielens"
LOCAL_DIR = f"/dbfs{DBFS_DIR}"          # local OS path to DBFS mount
ZIP_PATH  = f"{LOCAL_DIR}/ml-25m.zip"
DATA_PATH = f"{LOCAL_DIR}/ml-25m"       # extracted CSV directory

# Only download if data is not already present
if not os.path.exists(DATA_PATH):
    os.makedirs(LOCAL_DIR, exist_ok=True)

    url = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
    print("Downloading MovieLens 25M dataset (~250 MB) ...")

    with requests.get(url, stream=True) as r:
        r.raise_for_status()
        with open(ZIP_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):  # 1 MB chunks
                f.write(chunk)

    print("Extracting archive ...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(LOCAL_DIR)

    os.remove(ZIP_PATH)                  # clean up zip after extraction
    print("Dataset ready at:", DATA_PATH)
else:
    print("Dataset already present — skipping download.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.2: Define Schemas

# COMMAND ----------

ratings_schema = StructType([
    StructField("userId",    IntegerType(), True),
    StructField("movieId",   IntegerType(), True),
    StructField("rating",    FloatType(),   True),
    StructField("timestamp", IntegerType(), True),
])

movies_schema = StructType([
    StructField("movieId", IntegerType(), True),
    StructField("title",   StringType(),  True),
    StructField("genres",  StringType(),  True),
])

tags_schema = StructType([
    StructField("userId",    IntegerType(), True),
    StructField("movieId",   IntegerType(), True),
    StructField("tag",       StringType(),  True),
    StructField("timestamp", IntegerType(), True),
])

genome_scores_schema = StructType([
    StructField("movieId",   IntegerType(), True),
    StructField("tagId",     IntegerType(), True),
    StructField("relevance", FloatType(),   True),
])

genome_tags_schema = StructType([
    StructField("tagId", IntegerType(), True),
    StructField("tag",   StringType(),  True),
])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.3: Read CSV Files from DBFS

# COMMAND ----------

# NOTE: Use the dbfs:/ URI scheme so Spark can distribute reads across workers
SPARK_PATH = f"dbfs:{DBFS_DIR}/ml-25m"

ratings_df = spark.read \
    .option("header", "true") \
    .schema(ratings_schema) \
    .csv(f"{SPARK_PATH}/ratings.csv")

movies_df = spark.read \
    .option("header", "true") \
    .schema(movies_schema) \
    .csv(f"{SPARK_PATH}/movies.csv")

tags_df = spark.read \
    .option("header", "true") \
    .schema(tags_schema) \
    .csv(f"{SPARK_PATH}/tags.csv")

genome_scores_df = spark.read \
    .option("header", "true") \
    .schema(genome_scores_schema) \
    .csv(f"{SPARK_PATH}/genome-scores.csv")

genome_tags_df = spark.read \
    .option("header", "true") \
    .schema(genome_tags_schema) \
    .csv(f"{SPARK_PATH}/genome-tags.csv")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.4: Transform Timestamps

# COMMAND ----------

# Convert Unix epoch to proper TimestampType
ratings_df = ratings_df.withColumn(
    "rating_timestamp",
    from_unixtime(col("timestamp")).cast(TimestampType())
).drop("timestamp")

tags_df = tags_df.withColumn(
    "tag_timestamp",
    from_unixtime(col("timestamp")).cast(TimestampType())
).drop("timestamp")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.5: Write to Bronze Delta Tables

# COMMAND ----------

# Create bronze/silver/gold schemas
spark.sql("CREATE DATABASE IF NOT EXISTS movielens_bronze")
spark.sql("CREATE DATABASE IF NOT EXISTS movielens_silver")
spark.sql("CREATE DATABASE IF NOT EXISTS movielens_gold")

# Write Delta tables — Bronze layer
ratings_df.write \
    .mode("overwrite") \
    .format("delta") \
    .saveAsTable("movielens_bronze.ratings")

movies_df.write \
    .mode("overwrite") \
    .format("delta") \
    .saveAsTable("movielens_bronze.movies")

tags_df.write \
    .mode("overwrite") \
    .format("delta") \
    .saveAsTable("movielens_bronze.tags")

genome_scores_df.write \
    .mode("overwrite") \
    .format("delta") \
    .saveAsTable("movielens_bronze.genome_scores")

genome_tags_df.write \
    .mode("overwrite") \
    .format("delta") \
    .saveAsTable("movielens_bronze.genome_tags")

print("✅ Bronze layer tables created successfully!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1.6: Verify Counts

# COMMAND ----------

print(f"Ratings:       {ratings_df.count():>12,}")
print(f"Movies:        {movies_df.count():>12,}")
print(f"Tags:          {tags_df.count():>12,}")
print(f"Genome scores: {genome_scores_df.count():>12,}")
print(f"Genome tags:   {genome_tags_df.count():>12,}")

display(ratings_df.limit(5))
display(movies_df.limit(5))