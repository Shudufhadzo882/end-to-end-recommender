# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 1: Data Ingestion into Bronze Layer

# COMMAND ----------

# Install required libraries
%pip install kagglehub requests tqdm

# COMMAND ----------

import requests
import zipfile
import os
import shutil
from pyspark.sql.types import StructType, StructField, IntegerType, StringType, FloatType, TimestampType
from pyspark.sql.functions import col, from_unixtime

# Download MovieLens 25M
url = "https://files.grouplens.org/datasets/movielens/ml-25m.zip"
dbfs_path = "/FileStore/movielens/"

# Create directory
dbutils.fs.mkdirs(dbfs_path)

# Download to local and upload to DBFS
print("Downloading MovieLens 25M dataset...")
response = requests.get(url, stream=True)
zip_path = "/tmp/ml-25m.zip"

with open(zip_path, "wb") as f:
    for chunk in response.iter_content(chunk_size=8192):
        f.write(chunk)

# Extract locally
with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall("/tmp/movielens/")

print("Dataset extracted successfully!")

# COMMAND ----------

# Define schemas for each file
ratings_schema = StructType([
    StructField("userId", IntegerType(), True),
    StructField("movieId", IntegerType(), True),
    StructField("rating", FloatType(), True),
    StructField("timestamp", IntegerType(), True)
])

movies_schema = StructType([
    StructField("movieId", IntegerType(), True),
    StructField("title", StringType(), True),
    StructField("genres", StringType(), True)
])

tags_schema = StructType([
    StructField("userId", IntegerType(), True),
    StructField("movieId", IntegerType(), True),
    StructField("tag", StringType(), True),
    StructField("timestamp", IntegerType(), True)
])

genome_scores_schema = StructType([
    StructField("movieId", IntegerType(), True),
    StructField("tagId", IntegerType(), True),
    StructField("relevance", FloatType(), True)
])

genome_tags_schema = StructType([
    StructField("tagId", IntegerType(), True),
    StructField("tag", StringType(), True)
])

# COMMAND ----------

# Read CSV files with explicit schemas
ratings_df = spark.read \
    .option("header", "true") \
    .schema(ratings_schema) \
    .csv("file:///tmp/movielens/ml-25m/ratings.csv")

movies_df = spark.read \
    .option("header", "true") \
    .schema(movies_schema) \
    .csv("file:///tmp/movielens/ml-25m/movies.csv")

tags_df = spark.read \
    .option("header", "true") \
    .schema(tags_schema) \
    .csv("file:///tmp/movielens/ml-25m/tags.csv")

genome_scores_df = spark.read \
    .option("header", "true") \
    .schema(genome_scores_schema) \
    .csv("file:///tmp/movielens/ml-25m/genome-scores.csv")

genome_tags_df = spark.read \
    .option("header", "true") \
    .schema(genome_tags_schema) \
    .csv("file:///tmp/movielens/ml-25m/genome-tags.csv")

# COMMAND ----------

# Convert Unix timestamp to proper timestamp type for ratings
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
# MAGIC ## Write to Bronze Delta Tables

# COMMAND ----------

# Create database/schema for the project
spark.sql("CREATE DATABASE IF NOT EXISTS movielens_bronze")
spark.sql("CREATE DATABASE IF NOT EXISTS movielens_silver")
spark.sql("CREATE DATABASE IF NOT EXISTS movielens_gold")

# Write to Delta tables in bronze layer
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

print("Bronze layer tables created successfully!")

# COMMAND ----------

# Verify data loaded
print(f"Ratings count: {ratings_df.count():,}")
print(f"Movies count: {movies_df.count():,}")
print(f"Tags count: {tags_df.count():,}")
print(f"Genome scores count: {genome_scores_df.count():,}")

# Show sample from each table
display(ratings_df.limit(5))
display(movies_df.limit(5))