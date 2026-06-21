# Databricks notebook source
# Phase 7: Model Serving & Inference API

# COMMAND ----------

from pyspark.sql.functions import col, desc
import numpy as np

CATALOG = "workspace"

# COMMAND ----------

class MovieRecommender:
    def __init__(self):
        self.user_recs = spark.table(f"{CATALOG}.gold.user_recommendations")
        self.movies = spark.table(f"{CATALOG}.bronze.movies")
        self.movie_features = spark.table(f"{CATALOG}.silver.movie_features")
        self.movie_embeddings = spark.table(f"{CATALOG}.gold.movie_embeddings")

    def get_recommendations(self, user_id: int, n: int = 10) -> list:
        recs = self.user_recs \
            .filter(col("userId") == user_id) \
            .orderBy(desc("predicted_rating")) \
            .limit(n) \
            .collect()
        results = []
        for r in recs:
            movie = self.movies.filter(col("movieId") == r.movieId).select("title", "genres").first()
            results.append({
                "movieId": int(r.movieId),
                "title": movie.title if movie else "Unknown",
                "genres": movie.genres if movie else "",
                "predicted_rating": float(r.predicted_rating)
            })
        return results

    def get_similar_movies(self, movie_id: int, n: int = 10) -> list:
        target_emb = self.movie_embeddings.filter(col("movieId") == movie_id).select("embedding").first()
        if not target_emb:
            pop = self.movie_features \
                .filter(col("movie_rating_count") > 100) \
                .orderBy(desc("movie_avg_rating")) \
                .limit(n) \
                .collect()
            return [{"movieId": int(r.movieId), "similarity": 0.0} for r in pop]

        target_vec = np.array(target_emb.embedding, dtype=np.float32)
        all_embs = self.movie_embeddings.filter(col("movieId") != movie_id).collect()
        sims = []
        for emb in all_embs:
            vec = np.array(emb.embedding, dtype=np.float32)
            sim = float(np.dot(target_vec, vec) / (np.linalg.norm(target_vec) * np.linalg.norm(vec) + 1e-10))
            sims.append((int(emb.movieId), sim))
        sims.sort(key=lambda x: x[1], reverse=True)

        results = []
        for mid, sim in sims[:n]:
            movie = self.movies.filter(col("movieId") == mid).select("title", "genres").first()
            results.append({
                "movieId": mid,
                "title": movie.title if movie else "Unknown",
                "genres": movie.genres if movie else "",
                "similarity": round(sim, 4)
            })
        return results

    def recommend_for_new_user(self, top_genres: list = None, n: int = 10) -> list:
        from pyspark.sql.functions import col as c
        query = self.movie_features.alias("mf").filter(c("mf.movie_rating_count") > 100)
        if top_genres:
            like_clause = "|".join(top_genres)
            query = query.join(self.movies.alias("m"), c("mf.movieId") == c("m.movieId")) \
                .filter(c("m.genres").rlike(like_clause))
        pop = query.select("mf.*", "m.title", "m.genres") \
            .orderBy(desc("mf.movie_avg_rating")).limit(n).collect()
        return [{
            "movieId": int(r.movieId),
            "title": r.title,
            "genres": r.genres,
            "avg_rating": float(r.movie_avg_rating)
        } for r in pop]

# COMMAND ----------

recommender = MovieRecommender()

print("=== Recommendations for User 1 ===")
for i, rec in enumerate(recommender.get_recommendations(1, 5), 1):
    print(f"{i}. {rec['title']} ({rec['predicted_rating']:.2f})")

print("\n=== Similar Movies to Toy Story (movieId: 1) ===")
for i, m in enumerate(recommender.get_similar_movies(1, 5), 1):
    print(f"{i}. {m['title']} (sim: {m['similarity']})")

print("\n=== Cold-Start: Popular Action Movies ===")
for i, m in enumerate(recommender.recommend_for_new_user(["Action", "Sci-Fi"], 5), 1):
    print(f"{i}. {m['title']} ({m['avg_rating']:.2f})")

print("\nModel Serving setup complete!")
