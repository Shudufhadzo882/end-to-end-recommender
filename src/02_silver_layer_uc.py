# Databricks notebook source
# MAGIC %md
# MAGIC # Silver Layer - Feature Engineering

# COMMAND ----------

from pyspark.sql.functions import (
    col, count, avg, stddev, min, max, 
    datediff, current_timestamp, year, month,
    dayofweek, hour, split, explode, when,
    row_number, sum as spark_sum, lit, collect_list,
    size, array_contains, regexp_extract
)
from pyspark.sql.window import Window

CATALOG = "workspace"

# Load bronze data
ratings = spark.table(f"{CATALOG}.bronze.ratings")
movies = spark.table(f"{CATALOG}.bronze.movies")
tags = spark.table(f"{CATALOG}.bronze.tags")

# COMMAND ----------

# User-Level Features
user_features = ratings.groupBy("userId").agg(
    count("rating").alias("user_rating_count"),
    avg("rating").alias("user_avg_rating"),
    stddev("rating").alias("user_rating_stddev"),
    min("rating_timestamp").alias("user_first_rating_date"),
    max("rating_timestamp").alias("user_last_rating_date")
)

movies_with_ratings = ratings.join(movies, "movieId")
user_genre_ratings = movies_with_ratings \
    .withColumn("genre", explode(split(col("genres"), "\\|"))) \
    .groupBy("userId", "genre") \
    .agg(count("rating").alias("genre_count"), avg("rating").alias("genre_avg_rating"))

window_spec = Window.partitionBy("userId").orderBy(col("genre_count").desc())
user_top_genres = user_genre_ratings \
    .withColumn("rank", row_number().over(window_spec)) \
    .filter(col("rank") <= 3) \
    .groupBy("userId") \
    .agg(collect_list("genre").alias("user_top_genres"))

user_features_final = user_features \
    .join(user_top_genres, "userId", "left") \
    .withColumn("user_tenure_days", datediff(current_timestamp(), col("user_first_rating_date")))

user_features_final.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.silver.user_features")

# COMMAND ----------

# Movie-Level Features
movie_features = ratings.groupBy("movieId").agg(
    count("rating").alias("movie_rating_count"),
    avg("rating").alias("movie_avg_rating"),
    stddev("rating").alias("movie_rating_stddev")
)

genome_scores = spark.table(f"{CATALOG}.bronze.genome_scores")
genome_tags = spark.table(f"{CATALOG}.bronze.genome_tags")

top_tags_per_movie = genome_scores \
    .join(genome_tags, "tagId") \
    .withColumn("tag_rank", row_number().over(Window.partitionBy("movieId").orderBy(col("relevance").desc()))) \
    .filter(col("tag_rank") <= 5) \
    .groupBy("movieId") \
    .agg(collect_list("tag").alias("movie_top_tags"))

movie_features_final = movies \
    .join(movie_features, "movieId", "left") \
    .join(top_tags_per_movie, "movieId", "left") \
    .withColumn("release_year", regexp_extract(col("title"), r"\((\d{4})\)", 1).cast("int"))

movie_features_final.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.silver.movie_features")

# COMMAND ----------

# Synthetic User Demographics
from pyspark.sql.functions import rand, when, array

user_ids = spark.table(f"{CATALOG}.silver.user_features").select("userId").distinct()

synthetic_demographics = user_ids.select(
    "userId",
    when(rand() < 0.3, "18-24").when(rand() < 0.5, "25-34").when(rand() < 0.2, "35-44").when(rand() < 0.15, "45-54").otherwise("55+").alias("age_group"),
    when(rand() < 0.4, "North America").when(rand() < 0.25, "Europe").when(rand() < 0.15, "Asia Pacific").when(rand() < 0.1, "Latin America").otherwise("Other").alias("region"),
    when(rand() < 0.7, "free").when(rand() < 0.2, "premium").otherwise("family_plan").alias("membership_tier"),
    when(rand() < 0.4, array(lit("web"), lit("mobile"))).when(rand() < 0.3, array(lit("mobile"))).when(rand() < 0.2, array(lit("web"), lit("tv"))).otherwise(array(lit("web"), lit("mobile"), lit("tv"))).alias("devices")
)

synthetic_demographics.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.silver.user_demographics")

# COMMAND ----------

print("Silver layer complete!")
print(f"User features: {spark.table(f'{CATALOG}.silver.user_features').count():,}")
print(f"Movie features: {spark.table(f'{CATALOG}.silver.movie_features').count():,}")
print(f"Demographics: {spark.table(f'{CATALOG}.silver.user_demographics').count():,}")
