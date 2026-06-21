# Databricks notebook source
# ALS Model using implicit library (pure Python, no PySpark ML)

# COMMAND ----------

%pip install implicit scipy

# COMMAND ----------

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, coo_matrix
import implicit
import pyspark.sql.functions as F

CATALOG = "workspace"

# COMMAND ----------

ratings = spark.table(f"{CATALOG}.bronze.ratings") \
    .select("userId", "movieId", "rating") \
    .filter(F.col("rating") >= 4.0) \
    .dropDuplicates(["userId", "movieId"])
print(f"Total implicit feedback ratings: {ratings.count():,}")

# Sample to 80% for speed on serverless (25M is too large for single node)
total = ratings.count()
sample_frac = min(1.0, 2_000_000 / total)
if sample_frac < 1.0:
    ratings = ratings.sample(fraction=sample_frac, seed=42)
    print(f"Sampled to {ratings.count():,} ratings ({sample_frac:.1%})")

pdf = ratings.toPandas()
print(f"Users: {pdf['userId'].nunique():,}, Movies: {pdf['movieId'].nunique():,}")

# COMMAND ----------

user_ids = pdf["userId"].unique()
movie_ids = pdf["movieId"].unique()

user_map = {uid: i for i, uid in enumerate(user_ids)}
movie_map = {mid: i for i, mid in enumerate(movie_ids)}
reverse_movie_map = {i: mid for mid, i in movie_map.items()}

rows = pdf["userId"].map(user_map).values
cols = pdf["movieId"].map(movie_map).values
data = np.ones(len(pdf), dtype=np.float64)

sparse_matrix = coo_matrix((data, (rows, cols)), shape=(len(user_ids), len(movie_ids))).tocsr()
print(f"Sparse matrix shape: {sparse_matrix.shape}")
print(f"Density: {sparse_matrix.nnz / (sparse_matrix.shape[0] * sparse_matrix.shape[1]):.6%}")

# COMMAND ----------

model = implicit.als.AlternatingLeastSquares(
    factors=50,
    iterations=15,
    regularization=0.1,
    random_state=42
)

print("Training ALS model...")
model.fit(sparse_matrix)
print("Training complete!")

# COMMAND ----------

num_users = sparse_matrix.shape[0]
batch_size = 5000
all_recs = []

for start in range(0, num_users, batch_size):
    end = min(start + batch_size, num_users)
    batch_indices = np.arange(start, end)
    ids = model.recommend(batch_indices, sparse_matrix[batch_indices], N=10, filter_already_liked_items=True)
    for user_idx, (item_indices, scores) in enumerate(zip(ids[0], ids[1])):
        actual_user_idx = start + user_idx
        uid = user_ids[actual_user_idx]
        for item_idx, score in zip(item_indices, scores):
            all_recs.append((int(uid), int(reverse_movie_map[item_idx]), float(score)))
    print(f"  Processed users {start:,}-{end:,}")

recs_df = pd.DataFrame(all_recs, columns=["userId", "movieId", "predicted_rating"])
recs_spark = spark.createDataFrame(recs_df)
print(f"Total recommendations: {recs_spark.count():,}")

# COMMAND ----------

spark.sql(f"DROP TABLE IF EXISTS {CATALOG}.gold.user_recommendations")
recs_spark.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.gold.user_recommendations")
print("Written to workspace.gold.user_recommendations")

# COMMAND ----------

item_factors = model.item_factors
movie_embeddings = []

for i in range(item_factors.shape[0]):
    mid = reverse_movie_map[i]
    embedding = item_factors[i].tolist()
    movie_embeddings.append((int(mid), embedding))

embeddings_pdf = pd.DataFrame(movie_embeddings, columns=["movieId", "embedding"])
embeddings_spark = spark.createDataFrame(embeddings_pdf)
spark.sql(f"DROP TABLE IF EXISTS {CATALOG}.gold.movie_embeddings")
embeddings_spark.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.gold.movie_embeddings")
print(f"Written to workspace.gold.movie_embeddings ({embeddings_spark.count():,} embeddings)")

print("ALS implicit model complete!")
