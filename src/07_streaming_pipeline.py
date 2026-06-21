# Databricks notebook source
# Phase 8: Real-Time Streaming Pipeline

# COMMAND ----------

from pyspark.sql.functions import col, count, when, current_timestamp, lit, rand
from pyspark.sql.types import StructType, StructField, IntegerType, StringType, TimestampType, FloatType
import time, random
from datetime import datetime

CATALOG = "workspace"

# COMMAND ----------

# Simulated streaming: generate events in micro-batches
event_schema = StructType([
    StructField("userId", IntegerType()), StructField("movieId", IntegerType()),
    StructField("event_type", StringType()), StructField("rating", FloatType()),
    StructField("timestamp", TimestampType()), StructField("session_id", StringType())
])

NUM_USERS = spark.table(f"{CATALOG}.silver.user_features").count()
NUM_MOVIES = spark.table(f"{CATALOG}.bronze.movies").count()
print(f"User pool: {NUM_USERS}, Movie pool: {NUM_MOVIES}")

# COMMAND ----------

# Generate events in batches (since serverless may not support readStream)
batch_size = 10000
num_batches = 5
all_events = []

for batch in range(num_batches):
    batch_events = spark.range(batch_size).select(
        (rand() * NUM_USERS + 1).cast("int").alias("userId"),
        (rand() * NUM_MOVIES + 1).cast("int").alias("movieId"),
        when(rand() < 0.6, "view").when(rand() < 0.8, "watchlist_add").otherwise("rate").alias("event_type"),
        when(rand() < 0.1, (rand() * 5 + 1).cast("float")).alias("rating"),
        current_timestamp().alias("timestamp"),
        (rand() * 1000).cast("int").cast("string").alias("session_id")
    )
    all_events.append(batch_events)
    print(f"Batch {batch+1}: generated {batch_size} events")

events_df = all_events[0]
for df in all_events[1:]:
    events_df = events_df.union(df)

events_df.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.gold.streaming_events")
print(f"Saved {events_df.count():,} streaming events to gold.streaming_events")

# COMMAND ----------

# Real-time aggregation: popular movies by event count
popular_now = spark.table(f"{CATALOG}.gold.streaming_events") \
    .groupBy("movieId") \
    .agg(
        count("*").alias("event_count"),
        count(when(col("event_type") == "view", 1)).alias("views"),
        count(when(col("event_type") == "watchlist_add", 1)).alias("watchlist_adds"),
        count(when(col("event_type") == "rate", 1)).alias("ratings")
    ) \
    .orderBy(col("event_count").desc()) \
    .limit(20)

popular_now.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.gold.trending_movies")
print("Saved trending movies to gold.trending_movies")

# COMMAND ----------

from pyspark.sql.functions import desc

movies = spark.table(f"{CATALOG}.bronze.movies")
trending = spark.table(f"{CATALOG}.gold.trending_movies").join(movies.select("movieId", "title"), "movieId")
print("=== Trending Movies (from simulated events) ===")
trending.orderBy(desc("event_count")).show(10, truncate=False)

# COMMAND ----------

# A/B Test Framework for recommendations
class ABTestFramework:
    def assign_variant(self, user_id: int) -> str:
        return "A" if hash(str(user_id)) % 2 == 0 else "B"

    def get_recommendations(self, user_id: int, n: int = 10) -> list:
        variant = self.assign_variant(user_id)
        recs = spark.table(f"{CATALOG}.gold.user_recommendations") \
            .filter(col("userId") == user_id) \
            .orderBy(desc("predicted_rating")) \
            .limit(n) \
            .collect()
        result = []
        for r in recs:
            movie = spark.table(f"{CATALOG}.bronze.movies").filter(col("movieId") == r.movieId).first()
            result.append({
                "movieId": int(r.movieId),
                "title": movie.title if movie else "Unknown",
                "predicted_rating": float(r.predicted_rating),
                "variant": variant
            })
        return result

ab = ABTestFramework()
print("\n=== A/B Test: Recommendations for User 42 ===")
for r in ab.get_recommendations(42, 5):
    print(f"  [{r['variant']}] {r['title']} ({r['predicted_rating']:.2f})")

print("\nStreaming pipeline complete!")
