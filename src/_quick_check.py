CATALOG = "workspace"
rows = spark.table(f"{CATALOG}.gold.user_recommendations").count()
movies = spark.table(f"{CATALOG}.gold.movie_embeddings").count()
f"user_recommendations={rows} rows, movie_embeddings={movies} rows"
