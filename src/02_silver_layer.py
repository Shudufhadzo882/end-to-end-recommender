# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 2: Silver Layer - Feature Engineering

# COMMAND ----------

from pyspark.sql.functions import (
    col, count, avg, stddev, min, max, 
    datediff, current_timestamp, year, month,
    dayofweek, hour, split, explode, when,
    row_number, sum as spark_sum, lit, collect_list,
    size, array_contains, regexp_extract
)
from pyspark.sql.window import Window
from pyspark.sql.types import ArrayType, FloatType

# Load bronze data
ratings = spark.table("movielens_bronze.ratings")
movies = spark.table("movielens_bronze.movies")
tags = spark.table("movielens_bronze.tags")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.1: User-Level Features

# COMMAND ----------

# User rating behavior features
user_features = ratings.groupBy("userId").agg(
    count("rating").alias("user_rating_count"),
    avg("rating").alias("user_avg_rating"),
    stddev("rating").alias("user_rating_stddev"),
    min("rating_timestamp").alias("user_first_rating_date"),
    max("rating_timestamp").alias("user_last_rating_date")
)

# User genre preferences
movies_with_ratings = ratings.join(movies, "movieId")
user_genre_ratings = movies_with_ratings \
    .withColumn("genre", explode(split(col("genres"), "\\|"))) \
    .groupBy("userId", "genre") \
    .agg(
        count("rating").alias("genre_count"),
        avg("rating").alias("genre_avg_rating")
    )

# Get top 3 genres per user
window_spec = Window.partitionBy("userId").orderBy(col("genre_count").desc())
user_top_genres = user_genre_ratings \
    .withColumn("rank", row_number().over(window_spec)) \
    .filter(col("rank") <= 3) \
    .groupBy("userId") \
    .agg(collect_list("genre").alias("user_top_genres"))

# Combine user features
user_features_final = user_features \
    .join(user_top_genres, "userId", "left") \
    .withColumn("user_tenure_days", 
                datediff(current_timestamp(), col("user_first_rating_date")))

# Write to Silver layer
user_features_final.write \
    .mode("overwrite") \
    .format("delta") \
    .saveAsTable("movielens_silver.user_features")

display(user_features_final.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.2: Movie-Level Features

# COMMAND ----------

# Movie popularity and rating statistics
movie_features = ratings.groupBy("movieId").agg(
    count("rating").alias("movie_rating_count"),
    avg("rating").alias("movie_avg_rating"),
    stddev("rating").alias("movie_rating_stddev")
)

# Movie tag features from genome data
genome_scores = spark.table("movielens_bronze.genome_scores")
genome_tags = spark.table("movielens_bronze.genome_tags")

# Get top tags per movie (most relevant)
top_tags_per_movie = genome_scores \
    .join(genome_tags, "tagId") \
    .withColumn("tag_rank", 
                row_number().over(Window.partitionBy("movieId")
                                 .orderBy(col("relevance").desc()))) \
    .filter(col("tag_rank") <= 5) \
    .groupBy("movieId") \
    .agg(collect_list("tag").alias("movie_top_tags"))

# Combine movie features
movie_features_final = movies \
    .join(movie_features, "movieId", "left") \
    .join(top_tags_per_movie, "movieId", "left") \
    .withColumn("release_year", 
                regexp_extract(col("title"), r"\((\d{4})\)", 1).cast("int"))

# Write to Silver layer
movie_features_final.write \
    .mode("overwrite") \
    .format("delta") \
    .saveAsTable("movielens_silver.movie_features")

display(movie_features_final.limit(10))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2.3: Generate Synthetic User Demographics
# MAGIC For a production-like system, we need user demographic data

# COMMAND ----------

from pyspark.sql.functions import rand, when, array

# Generate synthetic user demographics
user_ids = spark.table("movielens_silver.user_features").select("userId").distinct()

synthetic_demographics = user_ids.select(
    "userId",
    # Age groups: skewed toward 18-45 for realistic movie viewing
    when(rand() < 0.3, "18-24")
    .when(rand() < 0.5, "25-34")
    .when(rand() < 0.2, "35-44")
    .when(rand() < 0.15, "45-54")
    .otherwise("55+").alias("age_group"),
    
    # Regions
    when(rand() < 0.4, "North America")
    .when(rand() < 0.25, "Europe")
    .when(rand() < 0.15, "Asia Pacific")
    .when(rand() < 0.1, "Latin America")
    .otherwise("Other").alias("region"),
    
    # Membership tier
    when(rand() < 0.7, "free")
    .when(rand() < 0.2, "premium")
    .otherwise("family_plan").alias("membership_tier"),
    
    # Device preferences
    when(rand() < 0.4, array(lit("web"), lit("mobile")))
    .when(rand() < 0.3, array(lit("mobile")))
    .when(rand() < 0.2, array(lit("web"), lit("tv")))
    .otherwise(array(lit("web"), lit("mobile"), lit("tv"))).alias("devices")
)

# Write to Silver layer
synthetic_demographics.write \
    .mode("overwrite") \
    .format("delta") \
    .saveAsTable("movielens_silver.user_demographics")

display(synthetic_demographics.limit(10))