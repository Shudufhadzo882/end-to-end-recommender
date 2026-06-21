# Databricks notebook source
# Phase 13: MLOps Infrastructure & CI/CD Pipeline

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13.1: Databricks Asset Bundle Configuration
# MAGIC See `databricks.yml` at the project root.

# COMMAND ----------

# MAGIC %md
# MAGIC ```yaml
# MAGIC # databricks.yml
# MAGIC bundle:
# MAGIC   name: end_to_end_recommender
# MAGIC include:
# MAGIC   - resources/*.yml
# MAGIC targets:
# MAGIC   dev:
# MAGIC     mode: development
# MAGIC     workspace:
# MAGIC       host: https://dbc-4650cca9-5f73.cloud.databricks.com/
# MAGIC       profile: End to End Recommender
# MAGIC ```

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13.2: Pipeline Overview
# MAGIC Our pipeline runs entirely on Databricks Serverless:
# MAGIC - Bronze: Volume (workspace.movielens.ml_25m) -> Bronze Delta tables
# MAGIC - Silver: Feature engineering on Bronze tables
# MAGIC - Gold: ALS model (implicit library) + serving + explanations + streaming
# MAGIC - All tables in `workspace.<schema>.<table>` (Unity Catalog)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13.3: Current State

print("=== Pipeline Overview ===")
print(f"  Bronze:  workspace.bronze.* (ratings, movies, tags, genome_scores, genome_tags)")
print(f"  Silver:  workspace.silver.* (user_features, movie_features, user_demographics)")
print(f"  Gold:    workspace.gold.* (user_recommendations, movie_embeddings)")
print(f"  Gold:    workspace.gold.* (recommendation_explanations, batch_explanations)")
print(f"  Gold:    workspace.gold.* (trending_movies, streaming_events)")
print(f"  Model:   ALS (implicit library, 50 factors)")
print(f"  Serving: MovieRecommender class")
print(f"  Stream:  Simulated event pipeline")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 13.4: GitHub Actions CI/CD

# MAGIC %md
# MAGIC ```yaml
# MAGIC name: MLOps Pipeline
# MAGIC on:
# MAGIC   push:
# MAGIC     branches: [main]
# MAGIC jobs:
# MAGIC   deploy:
# MAGIC     runs-on: ubuntu-latest
# MAGIC     steps:
# MAGIC       - uses: actions/checkout@v3
# MAGIC       - uses: databricks/setup-cli@main
# MAGIC       - name: Deploy Bundle
# MAGIC         run: |
# MAGIC           databricks bundle deploy -t dev
# MAGIC       - name: Run Pipeline
# MAGIC         run: |
# MAGIC           databricks jobs run-now --job-id <job-id>
# MAGIC ```

print("\nMLOps Infrastructure documented. Run `databricks bundle deploy -t dev` to deploy.")
