# Databricks notebook source
print("Bronze table check:")
try:
    cnt = spark.sql("SELECT COUNT(*) AS c FROM workspace.bronze.ratings").collect()[0]["c"]
    print(f"OK: workspace.bronze.ratings has {cnt:,} rows")
except Exception as e:
    print(f"FAIL ratings: {e}")

try:
    cnt = spark.sql("SELECT COUNT(*) AS c FROM workspace.bronze.movies").collect()[0]["c"]
    print(f"OK: workspace.bronze.movies has {cnt:,} rows")
except Exception as e:
    print(f"FAIL movies: {e}")

try:
    cnt = spark.sql("SELECT COUNT(*) AS c FROM workspace.bronze.tags").collect()[0]["c"]
    print(f"OK: workspace.bronze.tags has {cnt:,} rows")
except Exception as e:
    print(f"FAIL tags: {e}")

print("Done with bronze check")
