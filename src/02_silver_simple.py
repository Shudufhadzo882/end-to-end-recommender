# Databricks notebook source
from pyspark.sql.functions import (
    col, count, avg, stddev, min, max, datediff, current_timestamp,
    split, explode, when, row_number, collect_list, regexp_extract, rand, lit, array
)
from pyspark.sql.window import Window

CATALOG = "workspace"

print("Loading bronze tables...")
ratings = spark.table(f"{CATALOG}.bronze.ratings")
movies = spark.table(f"{CATALOG}.bronze.movies")
print(f"Loaded {ratings.count():,} ratings, {movies.count():,} movies")

# User features
user_features = ratings.groupBy("userId").agg(
    count("rating").alias("user_rating_count"),
    avg("rating").alias("user_avg_rating"),
    stddev("rating").alias("user_rating_stddev"),
    min("rating_timestamp").alias("user_first_rating_date"),
    max("rating_timestamp").alias("user_last_rating_date")
)

# User genre preferences
user_genre_ratings = ratings.join(movies, "movieId") \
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
print(f"User features: {user_features_final.count():,}")

# Movie features
movie_features = ratings.groupBy("movieId").agg(
    count("rating").alias("movie_rating_count"),
    avg("rating").alias("movie_avg_rating"),
    stddev("rating").alias("movie_rating_stddev"))
movie_features_final = movies.join(movie_features, "movieId", "left") \
    .withColumn("release_year", regexp_extract(col("title"), r"\((\d{4})\)", 1)) \
    .withColumn("release_year", when(col("release_year") == "", None).otherwise(col("release_year").cast("int")))
movie_features_final.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.silver.movie_features")
print(f"Movie features: {movie_features_final.count():,}")

# Synthetic demographics
user_ids = spark.table(f"{CATALOG}.silver.user_features").select("userId").distinct()
synthetic_demographics = user_ids.select(
    "userId",
    when(rand() < 0.3, "18-24").when(rand() < 0.5, "25-34").when(rand() < 0.2, "35-44").when(rand() < 0.15, "45-54").otherwise("55+").alias("age_group"),
    when(rand() < 0.4, "North America").when(rand() < 0.25, "Europe").when(rand() < 0.15, "Asia Pacific").when(rand() < 0.1, "Latin America").otherwise("Other").alias("region"),
    when(rand() < 0.7, "free").when(rand() < 0.2, "premium").otherwise("family_plan").alias("membership_tier"))
synthetic_demographics.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.silver.user_demographics")
print(f"Demographics: {synthetic_demographics.count():,}")
print("Silver layer complete!")
