# Databricks notebook source
# Verify ALS results

# COMMAND ----------

CATALOG = "workspace"

recs = spark.table(f"{CATALOG}.gold.user_recommendations")
print(f"User recommendations: {recs.count():,} rows")
recs.printSchema()
recs.show(20)

# COMMAND ----------

embeddings = spark.table(f"{CATALOG}.gold.movie_embeddings")
print(f"Movie embeddings: {embeddings.count():,} rows")
embeddings.printSchema()
embeddings.show(5, truncate=False)

# COMMAND ----------

recs.groupBy("userId").count().selectExpr("count(*) as users", "avg(count) as avg_recs_per_user", "max(count) as max_recs_per_user").show()

# COMMAND ----------

movies = spark.table(f"{CATALOG}.bronze.movies")
recs_with_titles = recs.join(movies.select("movieId", "title"), "movieId")
print("Sample recommendations with movie titles:")
recs_with_titles.orderBy("userId").show(30, truncate=False)
