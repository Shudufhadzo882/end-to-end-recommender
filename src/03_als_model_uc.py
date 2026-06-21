# Databricks notebook source
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator

CATALOG = "workspace"

ratings = spark.table(f"{CATALOG}.bronze.ratings")
ratings_sorted = ratings.orderBy("rating_timestamp")
train_ratings, test_ratings = ratings_sorted.randomSplit([0.8, 0.2], seed=42)
print(f"Train: {train_ratings.count():,}  Test: {test_ratings.count():,}")

# Hyperparameter tuning with smaller search space for speed
als = ALS(userCol="userId", itemCol="movieId", ratingCol="rating", coldStartStrategy="drop", nonnegative=True)
param_grid = ParamGridBuilder() \
    .addGrid(als.rank, [50]) \
    .addGrid(als.maxIter, [10]) \
    .addGrid(als.regParam, [0.1]) \
    .build()
evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
cv = CrossValidator(estimator=als, estimatorParamMaps=param_grid, evaluator=evaluator, numFolds=3, parallelism=4)

print("Training ALS model...")
cv_model = cv.fit(train_ratings)
best_model = cv_model.bestModel

predictions = best_model.transform(test_ratings)
rmse = evaluator.evaluate(predictions)
print(f"Test RMSE: {rmse:.4f}")
print(f"Best rank: {best_model.rank}")

# Generate recommendations
user_recs = best_model.recommendForAllUsers(10)
user_recs.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.gold.user_recommendations")
print(f"Recommendations: {user_recs.count():,}")

# Save item embeddings
item_factors = best_model.itemFactors
item_factors.write.mode("overwrite").format("delta").saveAsTable(f"{CATALOG}.gold.movie_embeddings")
print(f"Embeddings: {item_factors.count():,}")

print("ALS training complete!")
