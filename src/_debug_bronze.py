# Databricks notebook source
tables = ["workspace.bronze.ratings", "workspace.bronze.movies", "workspace.bronze.tags"]
for t in tables:
    try:
        spark.sql(f"SELECT COUNT(*) AS c FROM {t}").show()
    except Exception as e:
        print(f"FAIL {t}: {e}")
