# Databricks notebook source
# Project Summary

# COMMAND ----------

from datetime import datetime

CATALOG = "workspace"

print("=" * 70)
print("  END-TO-END RECOMMENDER SYSTEM -- PROJECT SUMMARY")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# COMMAND ----------

print("ARCHITECTURE (Medallion on Unity Catalog)")
print("-" * 60)
print("  Volume   : workspace.movielens.ml_25m (CSV source files)")
print("  Bronze   : workspace.bronze.* (raw ingestion)")
print("  Silver   : workspace.silver.* (features & demographics)")
print("  Gold     : workspace.gold.* (recommendations, embeddings, etc.)")
print("  Compute  : Databricks Serverless (no classic clusters)")
print()

# COMMAND ----------

print("DELTA TABLES")
print("-" * 60)
tables_info = [
    ("bronze.ratings", "25M ratings (userId, movieId, rating, timestamp)"),
    ("bronze.movies", "62K movies (movieId, title, genres)"),
    ("bronze.tags", "1M user-generated tags"),
    ("bronze.genome_scores", "20M genome tag relevance scores"),
    ("bronze.genome_tags", "1.1K genome tags"),
    ("silver.user_features", "162K user profiles (avg_rating, rating_count, genres)"),
    ("silver.movie_features", "62K movie stats (avg_rating, rating_count)"),
    ("silver.user_demographics", "162K synthetic demographics"),
    ("gold.user_recommendations", "ALS top-10 recommendations per user"),
    ("gold.movie_embeddings", "ALS 50-dim item factors"),
    ("gold.recommendation_explanations", "Rule-based explanations (sample)"),
    ("gold.batch_explanations", "Rule-based explanations (top 20 users)"),
    ("gold.trending_movies", "Streaming trending aggregations"),
    ("gold.streaming_events", "Simulated user events"),
]
for schema_table, desc in tables_info:
    try:
        cnt = spark.table(f"{CATALOG}.{schema_table}").count()
        print(f"  {schema_table:40s} {cnt:>8,} rows  | {desc}")
    except Exception as e:
        print(f"  {schema_table:40s} {'ERR':>8}      | {str(e)[:60]}")

# COMMAND ----------

print("MODEL")
print("-" * 60)
print("  Algorithm: ALS (Alternating Least Squares)")
print("  Library  : implicit (pure Python, no PySpark ML)")
print("  Factors  : 50")
print("  Iters    : 15")
print("  Reg      : 0.1")
print("  Input    : Implicit feedback (ratings >= 4.0)")
print("  Sampled  : ~2M interactions (subset of 25M)")
print()

# COMMAND ----------

print("NOTEBOOKS (in workspace)")
print("-" * 60)
notebooks = [
    "00_ingest_to_bronze.py    - Bronze ingestion from UC volume",
    "02_silver_simple.py       - Silver feature engineering",
    "03_als_implicit.py        - ALS training with implicit library",
    "03_gold_layer_uc.py       - Popularity-based gold (fallback)",
    "05_model_serving.py       - MovieRecommender serving class",
    "06_genai_explanations.py  - Rule-based recommendation explanations",
    "07_streaming_pipeline.py  - Simulated streaming + A/B testing",
    "12_demo.py                - End-to-end demo",
    "13_mlops_infrastructure.py- MLOps / CI-CD documentation",
]
for nb in notebooks:
    print(f"  {nb}")

# COMMAND ----------

print("HOW TO RE-RUN")
print("-" * 60)
print("  python submit_als.py     # ALS training")
print("  python submit_genai.py   # GenAI explanations")
print("  python submit_serving.py # Model serving demo")
print("  python submit_streaming.py # Streaming pipeline")
print("  python submit_demo.py    # Full demo")
print()
print("  Or deploy via DABs:")
print("    databricks bundle deploy -t dev")
print()

print("=" * 70)
print("  PROJECT COMPLETE")
print("=" * 70)
