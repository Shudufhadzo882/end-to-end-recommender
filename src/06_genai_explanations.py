# Databricks notebook source
# Phase 6: GenAI-Powered Recommendation Explanations

# COMMAND ----------

from collections import Counter
from pyspark.sql.functions import col, desc

CATALOG = "workspace"

# COMMAND ----------

class RecommendationExplainer:
    def __init__(self):
        self.movies = spark.table(f"{CATALOG}.bronze.movies")
        self.tags = spark.table(f"{CATALOG}.bronze.tags")
        self.genome_scores = spark.table(f"{CATALOG}.bronze.genome_scores")
        self.genome_tags = spark.table(f"{CATALOG}.bronze.genome_tags")
        self.user_features = spark.table(f"{CATALOG}.silver.user_features")
        self.movie_features = spark.table(f"{CATALOG}.silver.movie_features")

    def _get_user_profile(self, user_id: int) -> dict:
        user_ratings = spark.sql(f"""
            SELECT m.genres, r.rating, m.title
            FROM {CATALOG}.bronze.ratings r
            JOIN {CATALOG}.bronze.movies m ON r.movieId = m.movieId
            WHERE r.userId = {user_id}
            ORDER BY r.rating DESC
            LIMIT 10
        """).collect()

        user_feat = self.user_features.filter(col("userId") == user_id).first()

        genres = []
        for row in user_ratings:
            genres.extend(row.genres.split("|"))
        top_genres = [g for g, _ in Counter(genres).most_common(3)]

        return {
            "user_id": user_id,
            "avg_rating": float(user_feat.user_avg_rating) if user_feat else 3.5,
            "rating_count": int(user_feat.user_rating_count) if user_feat else 0,
            "top_genres": top_genres,
            "recent_movies": [(row.title, float(row.rating)) for row in user_ratings[:5]]
        }

    def _get_movie_features(self, movie_id: int) -> dict:
        movie = self.movies.filter(col("movieId") == movie_id).first()
        if not movie:
            return {}

        movie_feat = self.movie_features.filter(col("movieId") == movie_id).first()
        relevant_tags = spark.sql(f"""
            SELECT gt.tag
            FROM {CATALOG}.bronze.genome_scores gs
            JOIN {CATALOG}.bronze.genome_tags gt ON gs.tagId = gt.tagId
            WHERE gs.movieId = {movie_id}
            ORDER BY gs.relevance DESC
            LIMIT 10
        """).collect()

        return {
            "title": movie.title,
            "genres": movie.genres.split("|") if movie.genres else [],
            "avg_rating": float(movie_feat.movie_avg_rating) if movie_feat and hasattr(movie_feat, "movie_avg_rating") else None,
            "rating_count": int(movie_feat.movie_rating_count) if movie_feat and hasattr(movie_feat, "movie_rating_count") else 0,
            "tags": [r.tag for r in relevant_tags[:5]]
        }

    def generate_explanation(self, user_id: int, movie_id: int, predicted_rating: float) -> str:
        user_profile = self._get_user_profile(user_id)
        movie_features = self._get_movie_features(movie_id)
        if not movie_features:
            return "Could not generate explanation."
        return self._rule_based_explanation(user_profile, movie_features, predicted_rating)

    def _rule_based_explanation(self, user_profile: dict, movie_features: dict, predicted_rating: float) -> str:
        reasons = []
        matching_genres = set(movie_features["genres"]).intersection(set(user_profile["top_genres"]))
        if matching_genres:
            reasons.append(f"it's a {', '.join(matching_genres)} film you seem to enjoy")
        if movie_features["avg_rating"] and movie_features["avg_rating"] > 4.0:
            reasons.append(f"it's highly rated ({movie_features['avg_rating']}/5.0)")
        if movie_features["tags"]:
            reasons.append(f"it features {movie_features['tags'][0].lower()}")

        if not reasons:
            reasons.append("it matches your preferences")

        return f"We think you'll enjoy {movie_features['title']} because {', '.join(reasons)}. Predicted rating: {predicted_rating}/5.0."

# COMMAND ----------

# Generate explanations for a sample user's recommendations
explainer = RecommendationExplainer()

user_recs = spark.table(f"{CATALOG}.gold.user_recommendations") \
    .filter(col("userId") == 1) \
    .orderBy(desc("predicted_rating")) \
    .limit(5) \
    .collect()

print(f"\n=== Personalized Recommendations for User 1 ===\n")
all_explanations = []
for i, rec in enumerate(user_recs):
    movie = spark.table(f"{CATALOG}.bronze.movies").filter(col("movieId") == rec.movieId).first()
    title = movie.title if movie else f"Movie {rec.movieId}"
    explanation = explainer.generate_explanation(
        int(rec.userId), int(rec.movieId), float(rec.predicted_rating)
    )
    print(f"{i+1}. {title}")
    print(f"   Predicted: {rec.predicted_rating:.2f}/5.0")
    print(f"   Why: {explanation}\n")
    all_explanations.append({
        "userId": int(rec.userId),
        "movieId": int(rec.movieId),
        "predicted_rating": float(rec.predicted_rating),
        "explanation": explanation
    })

# COMMAND ----------

# Save explanations to gold layer
explanations_df = spark.createDataFrame(all_explanations)
spark.sql(f"DROP TABLE IF EXISTS {CATALOG}.gold.recommendation_explanations")
explanations_df.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.gold.recommendation_explanations")
print(f"Saved {len(all_explanations)} explanations to gold.recommendation_explanations")

# COMMAND ----------

# Batch explanations for top 20 users
top_users = [r.userId for r in spark.sql(f"SELECT DISTINCT userId FROM {CATALOG}.gold.user_recommendations LIMIT 20").collect()]

batch_explanations = []
for uid in top_users:
    user_recs = spark.table(f"{CATALOG}.gold.user_recommendations") \
        .filter(col("userId") == uid) \
        .orderBy(desc("predicted_rating")) \
        .limit(10) \
        .collect()
    user_profile = explainer._get_user_profile(int(uid))
    for rec in user_recs:
        movie_feats = explainer._get_movie_features(int(rec.movieId))
        explanation = explainer._rule_based_explanation(
            user_profile, movie_feats, float(rec.predicted_rating)
        )
        batch_explanations.append({
            "userId": int(uid),
            "movieId": int(rec.movieId),
            "predicted_rating": float(rec.predicted_rating),
            "explanation": explanation
        })

if batch_explanations:
    explanations_batch_df = spark.createDataFrame(batch_explanations)
    spark.sql(f"DROP TABLE IF EXISTS {CATALOG}.gold.batch_explanations")
    explanations_batch_df.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.gold.batch_explanations")
print(f"Saved {len(batch_explanations)} batch explanations to gold.batch_explanations")

print("GenAI Explanation Layer complete!")
