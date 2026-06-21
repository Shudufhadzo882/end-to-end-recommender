CATALOG = "workspace"
tables = ["gold.user_recommendations", "gold.movie_embeddings", "gold.popular_movies"]
for t in tables:
    df = spark.table(f"{CATALOG}.{t}")
    print(f"{t}: {df.count():,} rows")
    df.printSchema()
    df.show(5, truncate=False)
    print("---")
