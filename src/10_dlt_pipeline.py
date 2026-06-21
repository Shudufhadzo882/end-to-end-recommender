# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 10: Delta Live Tables Pipeline
# MAGIC
# MAGIC This notebook defines a DLT pipeline that automates the entire ETL process with data quality checks.

# COMMAND ----------

import dlt
from pyspark.sql.functions import (
    col, expr, when, lit, current_timestamp, 
    datediff, count, avg, stddev, max, min,
    collect_list, row_number, regexp_extract, split, explode
)
from pyspark.sql.window import Window

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10.1: Bronze Layer - Raw Ingestion with Expectations

# COMMAND ----------

@dlt.table(
    comment="Raw ratings data with quality constraints",
    table_properties={"quality": "bronze"}
)
@dlt.expect_or_drop("valid_rating_range", "rating >= 0.5 AND rating <= 5.0")
@dlt.expect_or_drop("valid_user_id", "userId IS NOT NULL AND userId > 0")
@dlt.expect_or_drop("valid_movie_id", "movieId IS NOT NULL AND movieId > 0")
def bronze_ratings():
    """Ingest raw ratings with data quality checks"""
    return (
        spark.readStream
            .format("cloudFiles")
            .option("cloudFiles.format", "csv")
            .option("header", "true")
            .option("inferSchema", "true")
            .load("/mnt/movielens/landing/ratings/")
            .withColumn("ingestion_timestamp", current_timestamp())
    )

@dlt.table(
    comment="Raw movies data with quality constraints",
    table_properties={"quality": "bronze"}
)
@dlt.expect_or_drop("valid_title", "title IS NOT NULL AND title != ''")
@dlt.expect_or_drop("valid_genres", "genres IS NOT NULL AND genres != '(no genres listed)'")
def bronze_movies():
    """Ingest movie metadata with quality checks"""
    return (
        spark.readStream
            .format("cloudFiles")
            .option("cloudFiles.format", "csv")
            .option("header", "true")
            .option("inferSchema", "true")
            .load("/mnt/movielens/landing/movies/")
            .withColumn("ingestion_timestamp", current_timestamp())
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10.2: Silver Layer - Feature Engineering

# COMMAND ----------

@dlt.table(
    comment="Cleaned and enriched user features",
    table_properties={"quality": "silver"}
)
@dlt.expect_or_fail("valid_rating_count", "user_rating_count > 0")
def silver_user_features():
    """Create user-level features with aggregations"""
    
    # Define window for top genres
    window_spec = Window.partitionBy("userId").orderBy(col("genre_count").desc())
    
    # Calculate user features from bronze ratings
    user_stats = dlt.read("bronze_ratings").groupBy("userId").agg(
        count("rating").alias("user_rating_count"),
        avg("rating").alias("user_avg_rating"),
        stddev("rating").alias("user_rating_stddev"),
        min("rating_timestamp").alias("user_first_rating_date"),
        max("rating_timestamp").alias("user_last_rating_date")
    )
    
    # Calculate genre preferences
    user_genres = (
        dlt.read("bronze_ratings")
        .join(dlt.read("bronze_movies"), "movieId")
        .withColumn("genre", explode(split(col("genres"), "\\|")))
        .groupBy("userId", "genre")
        .agg(
            count("rating").alias("genre_count"),
            avg("rating").alias("genre_avg_rating")
        )
        .withColumn("rank", row_number().over(window_spec))
        .filter("rank <= 5")
        .groupBy("userId")
        .agg(collect_list("genre").alias("user_top_genres"))
    )
    
    return (
        user_stats
        .join(user_genres, "userId", "left")
        .withColumn("user_tenure_days", 
                    datediff(current_timestamp(), col("user_first_rating_date")))
    )

@dlt.table(
    comment="Movie features with popularity metrics",
    table_properties={"quality": "silver"}
)
@dlt.expect_or_fail("valid_movie_stats", "movie_rating_count > 0")
def silver_movie_features():
    """Create movie-level features"""
    
    movie_stats = dlt.read("bronze_ratings").groupBy("movieId").agg(
        count("rating").alias("movie_rating_count"),
        avg("rating").alias("movie_avg_rating"),
        stddev("rating").alias("movie_rating_stddev"),
        max("rating_timestamp").alias("last_rating_date")
    )
    
    return (
        dlt.read("bronze_movies")
        .join(movie_stats, "movieId", "left")
        .withColumn("release_year", 
                    regexp_extract(col("title"), r"\((\d{4})\)", 1).cast("int"))
        .withColumn("days_since_last_rating",
                    datediff(current_timestamp(), col("last_rating_date")))
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10.3: Gold Layer - Aggregations & Business Logic

# COMMAND ----------

@dlt.table(
    comment="Popular movies in last 30 days for cold-start recommendations",
    table_properties={"quality": "gold"}
)
def gold_trending_movies():
    """Identify trending movies based on recent activity"""
    thirty_days_ago = expr("current_timestamp() - interval 30 days")
    
    recent_ratings = (
        dlt.read("bronze_ratings")
        .filter(col("rating_timestamp") >= thirty_days_ago)
    )
    
    trending = (
        recent_ratings
        .groupBy("movieId")
        .agg(
            count("rating").alias("recent_ratings_count"),
            avg("rating").alias("recent_avg_rating"),
            count(when(col("rating") >= 4.0, 1)).alias("high_ratings_count")
        )
        .filter("recent_ratings_count >= 10")
    )
    
    return (
        trending
        .join(dlt.read("bronze_movies"), "movieId")
        .withColumn("trending_score", 
                    col("high_ratings_count") / col("recent_ratings_count"))
        .orderBy(col("trending_score").desc())
    )

@dlt.table(
    comment="Genre-based recommendations for personalization",
    table_properties={"quality": "gold"}
)
def gold_genre_recommendations():
    """Pre-compute top movies by genre for genre-based recommendations"""
    
    movie_features = dlt.read("silver_movie_features")
    
    return (
        movie_features
        .filter("movie_rating_count >= 50")
        .withColumn("genre", explode(split(col("genres"), "\\|")))
        .withColumn("rank", 
                    row_number().over(
                        Window.partitionBy("genre")
                        .orderBy(col("movie_avg_rating").desc())
                    ))
        .filter("rank <= 20")
        .select("genre", "movieId", "title", "movie_avg_rating", "rank")
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 10.4: DLT Pipeline Configuration
# MAGIC
# MAGIC This pipeline would be configured in the Databricks UI with:
# MAGIC - **Pipeline Mode:** Triggered
# MAGIC - **Cluster Policy:** Auto-optimized
# MAGIC - **Target Schema:** movielens_prod
# MAGIC - **Storage Location:** /mnt/movielens/dlt-pipeline/
# MAGIC - **Notifications:** Email on failure