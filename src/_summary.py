# Databricks notebook source
from pyspark.sql.functions import col
CATALOG = "workspace"

lines = []
tables = [
    f"{CATALOG}.bronze.ratings",
    f"{CATALOG}.bronze.movies",
    f"{CATALOG}.bronze.tags",
    f"{CATALOG}.bronze.genome_scores",
    f"{CATALOG}.bronze.genome_tags",
    f"{CATALOG}.silver.user_features",
    f"{CATALOG}.silver.movie_features",
    f"{CATALOG}.silver.user_demographics",
    f"{CATALOG}.gold.popular_movies",
    f"{CATALOG}.gold.user_recommendations",
]
for t in tables:
    try:
        cnt = spark.table(t).count()
        cols = spark.table(t).columns
        lines.append(f"OK  {t}: {cnt:>10,} rows  [{', '.join(cols[:4])}{'...' if len(cols) > 4 else ''}]")
    except Exception as e:
        lines.append(f"ERR {t}: {e}")

output = "\n".join(lines)
print(output)
dbutils.notebook.exit(output)
