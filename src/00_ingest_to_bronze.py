# Databricks notebook source
# MAGIC %md
# MAGIC # Bronze Layer Ingestion from Unity Catalog Volume

# COMMAND ----------

from pyspark.sql.types import StructType, StructField, IntegerType, StringType, FloatType, TimestampType
from pyspark.sql.functions import col, from_unixtime

volume_path = "/Volumes/workspace/movielens/ml_25m"
catalog = "workspace"
schema = "movielens"

# COMMAND ----------

# Create databases
spark.sql(f"CREATE CATALOG IF NOT EXISTS {catalog}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.bronze")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.silver")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.gold")

# COMMAND ----------

# Define schemas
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

# Read CSV files from volume
ratings_df = spark.read.option("header", "true").schema(ratings_schema).csv(f"{volume_path}/ratings.csv")
movies_df = spark.read.option("header", "true").schema(movies_schema).csv(f"{volume_path}/movies.csv")
tags_df = spark.read.option("header", "true").schema(tags_schema).csv(f"{volume_path}/tags.csv")
genome_scores_df = spark.read.option("header", "true").schema(genome_scores_schema).csv(f"{volume_path}/genome-scores.csv")
genome_tags_df = spark.read.option("header", "true").schema(genome_tags_schema).csv(f"{volume_path}/genome-tags.csv")

# COMMAND ----------

# Convert timestamps
ratings_df = ratings_df.withColumn("rating_timestamp", from_unixtime(col("timestamp")).cast(TimestampType())).drop("timestamp")
tags_df = tags_df.withColumn("tag_timestamp", from_unixtime(col("timestamp")).cast(TimestampType())).drop("timestamp")

# COMMAND ----------

# Write to bronze Delta tables
ratings_df.write.mode("overwrite").format("delta").saveAsTable(f"{catalog}.bronze.ratings")
movies_df.write.mode("overwrite").format("delta").saveAsTable(f"{catalog}.bronze.movies")
tags_df.write.mode("overwrite").format("delta").saveAsTable(f"{catalog}.bronze.tags")
genome_scores_df.write.mode("overwrite").format("delta").saveAsTable(f"{catalog}.bronze.genome_scores")
genome_tags_df.write.mode("overwrite").format("delta").saveAsTable(f"{catalog}.bronze.genome_tags")

# COMMAND ----------

# Verify
print(f"Ratings: {ratings_df.count():,}")
print(f"Movies: {movies_df.count():,}")
print(f"Tags: {tags_df.count():,}")
print(f"Genome scores: {genome_scores_df.count():,}")
print(f"Genome tags: {genome_tags_df.count():,}")
