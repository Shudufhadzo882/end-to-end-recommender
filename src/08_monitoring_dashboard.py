# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 8: Monitoring Dashboard & Data Quality

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8.1: Model Performance Monitoring

# COMMAND ----------

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pyspark.sql.functions import (
    datediff, current_date, from_unixtime, 
    avg, count, stddev, skewness, kurtosis
)

# Load prediction history (simulated)
# In production, you'd log every prediction and actual rating

# Create a simulated monitoring dataset
monitoring_data = spark.sql("""
    SELECT 
        r.userId,
        r.movieId,
        r.rating as actual_rating,
        r.rating_timestamp,
        m.title,
        m.genres
    FROM movielens_bronze.ratings r
    JOIN movielens_bronze.movies m ON r.movieId = m.movieId
    WHERE r.rating_timestamp >= '2019-01-01'
    ORDER BY r.rating_timestamp DESC
    LIMIT 10000
""")

# Add simulated predictions (in reality, you'd join with prediction logs)
from pyspark.sql.functions import rand

monitoring_data_with_preds = monitoring_data.withColumn(
    "predicted_rating",
    (col("actual_rating") + (rand() * 2 - 1) * 0.5)
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8.2: Build Monitoring Metrics

# COMMAND ----------

# Calculate performance metrics over time
performance_over_time = monitoring_data_with_preds \
    .withColumn("date", from_unixtime(col("rating_timestamp").cast("long")).cast("date")) \
    .groupBy("date") \
    .agg(
        count("*").alias("prediction_count"),
        avg(col("actual_rating") - col("predicted_rating")).alias("mean_error"),
        stddev(col("actual_rating") - col("predicted_rating")).alias("std_error"),
        avg((col("actual_rating") - col("predicted_rating")) ** 2).alias("mse")
    ) \
    .orderBy("date")

# Convert to Pandas for visualization
perf_pd = performance_over_time.toPandas()

# Create monitoring plots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Mean Error over time
axes[0, 0].plot(perf_pd['date'], perf_pd['mean_error'], marker='o')
axes[0, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
axes[0, 0].set_title('Mean Prediction Error Over Time')
axes[0, 0].set_xlabel('Date')
axes[0, 0].set_ylabel('Mean Error')
axes[0, 0].tick_params(axis='x', rotation=45)

# Plot 2: MSE over time
axes[0, 1].plot(perf_pd['date'], perf_pd['mse'], marker='o', color='orange')
axes[0, 1].set_title('Mean Squared Error Over Time')
axes[0, 1].set_xlabel('Date')
axes[0, 1].set_ylabel('MSE')
axes[0, 1].tick_params(axis='x', rotation=45)

# Plot 3: Prediction Count
axes[1, 0].bar(perf_pd['date'], perf_pd['prediction_count'], color='green', alpha=0.7)
axes[1, 0].set_title('Prediction Volume Over Time')
axes[1, 0].set_xlabel('Date')
axes[1, 0].set_ylabel('Number of Predictions')
axes[1, 0].tick_params(axis='x', rotation=45)

# Plot 4: Error Distribution
error_sample = monitoring_data_with_preds \
    .select((col("actual_rating") - col("predicted_rating")).alias("error")) \
    .limit(1000) \
    .toPandas()

axes[1, 1].hist(error_sample['error'], bins=30, alpha=0.7, color='purple')
axes[1, 1].axvline(x=0, color='r', linestyle='--', alpha=0.5)
axes[1, 1].set_title('Error Distribution')
axes[1, 1].set_xlabel('Prediction Error')
axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8.3: Data Quality Monitoring with Delta Live Tables Expectations

# COMMAND ----------

# Define data quality rules (these would go in DLT pipeline)
data_quality_queries = """
-- Check for null values in critical fields
SELECT 
    'null_userId' as check_name,
    COUNT(*) as violation_count
FROM movielens_bronze.ratings
WHERE userId IS NULL

UNION ALL

SELECT 
    'null_movieId',
    COUNT(*)
FROM movielens_bronze.ratings
WHERE movieId IS NULL

UNION ALL

SELECT 
    'invalid_rating',
    COUNT(*)
FROM movielens_bronze.ratings
WHERE rating < 0.5 OR rating > 5.0

UNION ALL

SELECT 
    'orphaned_movieId',
    COUNT(*)
FROM movielens_bronze.ratings r
LEFT JOIN movielens_bronze.movies m ON r.movieId = m.movieId
WHERE m.movieId IS NULL
"""

quality_results = spark.sql(data_quality_queries)
display(quality_results)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8.4: Recommendation Diversity Metrics

# COMMAND ----------

# Calculate recommendation diversity
def calculate_diversity_metrics(user_recs, n_samples=100):
    """
    Calculate diversity of recommendations across users
    """
    
    # Sample users for efficiency
    user_sample = user_recs.limit(n_samples)
    
    # Calculate metrics
    metrics = user_sample.select(
        avg("user_avg_rating").alias("avg_user_rating"),
        stddev("user_avg_rating").alias("std_user_rating"),
        avg("user_rating_count").alias("avg_ratings_per_user"),
        avg("user_rating_stddev").alias("avg_user_stddev")
    ).first()
    
    # Calculate genre diversity across recommendations
    recs_with_movies = user_recs \
        .join(spark.table("movielens_bronze.movies"), "movieId") \
        .limit(1000)
    
    genre_diversity = recs_with_movies \
        .withColumn("genre", explode(split(col("genres"), "\\|"))) \
        .groupBy("genre") \
        .count() \
        .orderBy("count", ascending=False)
    
    return {
        "avg_user_rating": metrics.avg_user_rating,
        "std_user_rating": metrics.std_user_rating,
        "avg_ratings_per_user": metrics.avg_ratings_per_user,
        "genre_distribution": genre_diversity.toPandas().to_dict('records')
    }

# Calculate diversity
user_features_for_diversity = spark.table("movielens_silver.user_features")
diversity_metrics = calculate_diversity_metrics(user_features_for_diversity)

print("=== Recommendation System Diversity Metrics ===")
print(f"Average User Rating: {diversity_metrics['avg_user_rating']:.2f}")
print(f"Std Dev User Rating: {diversity_metrics['std_user_rating']:.2f}")
print(f"Average Ratings per User: {diversity_metrics['avg_ratings_per_user']:.0f}")
print("\nGenre Distribution:")
for genre_stats in diversity_metrics['genre_distribution'][:5]:
    print(f"  {genre_stats['genre']}: {genre_stats['count']}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8.5: Create SQL Dashboard Queries

# COMMAND ----------

# MAGIC %md
# MAGIC ### Queries for Databricks SQL Dashboard
# MAGIC These queries can be used to create a production monitoring dashboard

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Dashboard Query 1: Top 10 Recommended Movies Today
# MAGIC SELECT 
# MAGIC   m.title,
# MAGIC   COUNT(*) as recommendation_count,
# MAGIC   AVG(r.predicted_rating) as avg_predicted_rating
# MAGIC FROM movielens_gold.user_recommendations r
# MAGIC JOIN movielens_bronze.movies m ON r.movieId = m.movieId
# MAGIC WHERE r.recommendation_date = CURRENT_DATE()
# MAGIC GROUP BY m.title
# MAGIC ORDER BY recommendation_count DESC
# MAGIC LIMIT 10;

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Dashboard Query 2: Real-time Event Stream Monitoring
# MAGIC SELECT
# MAGIC   window.start as time_window,
# MAGIC   event_type,
# MAGIC   COUNT(*) as event_count,
# MAGIC   COUNT(DISTINCT userId) as unique_users,
# MAGIC   COUNT(DISTINCT movieId) as unique_movies
# MAGIC FROM movielens_gold.streaming_popular_movies
# MAGIC WHERE window.start >= CURRENT_TIMESTAMP() - INTERVAL 1 HOUR
# MAGIC GROUP BY window.start, event_type
# MAGIC ORDER BY window.start DESC;

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Dashboard Query 3: A/B Test Performance
# MAGIC SELECT
# MAGIC   variant,
# MAGIC   action,
# MAGIC   COUNT(*) as event_count,
# MAGIC   COUNT(DISTINCT userId) as unique_users,
# MAGIC   COUNT(DISTINCT movieId) as unique_movies
# MAGIC FROM movielens_gold.ab_test_events
# MAGIC WHERE timestamp >= CURRENT_DATE() - INTERVAL 7 DAYS
# MAGIC GROUP BY variant, action
# MAGIC ORDER BY variant, action;