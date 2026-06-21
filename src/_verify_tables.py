# Databricks notebook source
table_names = ["workspace.bronze.ratings", "workspace.bronze.movies", "workspace.bronze.tags", "workspace.bronze.genome_scores", "workspace.bronze.genome_tags"]
for t in table_names:
    try:
        cnt = spark.table(t).count()
        print(f"OK: {t} - {cnt:,} rows")
    except Exception as e:
        print(f"ERR: {t} - {e}")
