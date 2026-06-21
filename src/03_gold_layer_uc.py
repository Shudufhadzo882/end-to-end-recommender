# Databricks notebook source
# Gold Layer - Popularity & Content-Based Recommendations

CATALOG = "workspace"

popular_movies = spark.sql(f"""
SELECT m.movieId, m.title, m.genres,
       COALESCE(mf.movie_avg_rating, 0) as avg_rating,
       COALESCE(mf.movie_rating_count, 0) as rating_count,
       ROW_NUMBER() OVER (ORDER BY mf.movie_rating_count DESC, mf.movie_avg_rating DESC) as rank
FROM {CATALOG}.bronze.movies m
LEFT JOIN {CATALOG}.silver.movie_features mf ON m.movieId = mf.movieId
WHERE mf.movie_rating_count > 50
""")
popular_movies.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.gold.popular_movies")
popular_movies.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.gold.user_recommendations")
print(f"Gold layer: popular_movies={popular_movies.count():,}")
