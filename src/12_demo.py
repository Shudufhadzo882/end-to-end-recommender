# Databricks notebook source
# Phase 12: End-to-End Demonstration

# COMMAND ----------

from pyspark.sql.functions import col, desc
from datetime import datetime

CATALOG = "workspace"

# COMMAND ----------

print("=" * 70)
print("  MOVIELENS RECOMMENDATION SYSTEM DEMO")
print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("=" * 70)

# COMMAND ----------

tables = [
    ("bronze.ratings", "b.ratings"),
    ("bronze.movies", "b.movies"),
    ("silver.user_features", "s.user_features"),
    ("silver.movie_features", "s.movie_features"),
    ("gold.user_recommendations", "g.user_recommendations"),
    ("gold.movie_embeddings", "g.movie_embeddings"),
    ("gold.trending_movies", "g.trending_movies"),
]

print("SYSTEM HEALTH CHECK")
healthy = 0
for schema_table, descr in tables:
    try:
        cnt = spark.table(f"{CATALOG}.{schema_table}").count()
        print(f"  OK  {descr}: {cnt:,} rows")
        healthy += 1
    except Exception as e:
        print(f"  ERR {descr}: {str(e)[:80]}")
print(f"Health: {healthy}/{len(tables)}")

# COMMAND ----------

def show_user(user_id):
    print(f"\nUSER {user_id}")
    print("-" * 50)

    recs = (
        spark.table(f"{CATALOG}.gold.user_recommendations")
        .filter(col("userId") == user_id)
        .orderBy(desc("predicted_rating"))
        .limit(5)
        .collect()
    )
    if not recs:
        print("  No recommendations found")
        return

    movies_df = spark.table(f"{CATALOG}.bronze.movies")

    print("  TOP RECOMMENDATIONS:")
    for i, r in enumerate(recs, 1):
        movie = movies_df.filter(col("movieId") == r.movieId).first()
        title = movie.title if movie else f"Movie {r.movieId}"
        genres = movie.genres if movie else ""
        print(f"    {i}. {title} | {genres} | rating: {r.predicted_rating:.2f}")

    print("  SIMILAR MOVIES (first rec):")
    emb = spark.table(f"{CATALOG}.gold.movie_embeddings")
    first_rec = recs[0]
    target = emb.filter(col("movieId") == first_rec.movieId).first()
    if target:
        tv = list(target.embedding)
        others = emb.filter(col("movieId") != first_rec.movieId).limit(1000).collect()
        sims = []
        for e in others:
            ev = list(e.embedding)
            dot = sum(a * b for a, b in zip(tv, ev))
            nt = sum(a * a for a in tv) ** 0.5
            ne = sum(b * b for b in ev) ** 0.5
            if nt * ne > 0:
                sims.append((int(e.movieId), dot / (nt * ne)))
        sims.sort(key=lambda x: x[1], reverse=True)
        for i, (mid, s) in enumerate(sims[:3], 1):
            m = movies_df.filter(col("movieId") == mid).first()
            print(f"    {i}. {m.title if m else mid} (sim: {s:.3f})")

# COMMAND ----------

for uid in [1, 100, 1000]:
    show_user(uid)

# COMMAND ----------

print("\nTRENDING MOVIES (from streaming)")
trending = (
    spark.table(f"{CATALOG}.gold.trending_movies")
    .join(
        spark.table(f"{CATALOG}.bronze.movies").select("movieId", "title"),
        "movieId",
    )
    .orderBy(desc("event_count"))
    .limit(10)
    .collect()
)
for i, r in enumerate(trending, 1):
    print(f"  {i}. {r.title} ({r.event_count} events)")

# COMMAND ----------

print("\nPIPELINE SUMMARY")
print("  Bronze : ratings, movies, tags")
print("  Silver : user_features, movie_features, user_demographics")
print("  Gold   : user_recommendations (ALS), movie_embeddings")
print("  Gold   : recommendation_explanations, batch_explanations")
print("  Gold   : trending_movies, streaming_events")
print("  Model  : ALS (implicit library, 50 factors)")
print("  Serving: MovieRecommender with cold-start fallback")
print("  Stream : Simulated event pipeline with A/B testing")

print("\nDEMO COMPLETE")
