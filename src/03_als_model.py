# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 3: Collaborative Filtering Model with ALS

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.1: Prepare Training Data

# COMMAND ----------

from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.tuning import ParamGridBuilder, CrossValidator
from pyspark.ml.feature import StringIndexer
import mlflow
import mlflow.spark
from pyspark.sql.functions import rand

# Load ratings
ratings = spark.table("movielens_bronze.ratings")

# Create train/test split (80/20) by time to avoid data leakage
ratings_sorted = ratings.orderBy("rating_timestamp")
train_ratings, test_ratings = ratings_sorted.randomSplit([0.8, 0.2], seed=42)

print(f"Training ratings: {train_ratings.count():,}")
print(f"Test ratings: {test_ratings.count():,}")

# Cache for performance
train_ratings.cache()
test_ratings.cache()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3.2: Train ALS Model with MLflow Tracking

# COMMAND ----------

# Enable MLflow autologging
mlflow.spark.autolog()

# Start an MLflow experiment
mlflow.set_experiment("/Shared/movielens-recommender")

with mlflow.start_run(run_name="ALS_Collaborative_Filtering"):
    
    # Define ALS model
    als = ALS(
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        coldStartStrategy="drop",
        nonnegative=True,
        implicitPrefs=False
    )
    
    # Hyperparameter grid
    param_grid = ParamGridBuilder() \
        .addGrid(als.rank, [10, 50, 100]) \
        .addGrid(als.maxIter, [10]) \
        .addGrid(als.regParam, [0.01, 0.1]) \
        .build()
    
    # Evaluator
    evaluator = RegressionEvaluator(
        metricName="rmse",
        labelCol="rating",
        predictionCol="prediction"
    )
    
    # Cross-validation
    cv = CrossValidator(
        estimator=als,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        numFolds=3,
        parallelism=4
    )
    
    # Train model
    print("Training ALS model with cross-validation...")
    cv_model = cv.fit(train_ratings)
    
    # Best model
    best_model = cv_model.bestModel
    
    # Make predictions on test set
    predictions = best_model.transform(test_ratings)
    
    # Evaluate
    rmse = evaluator.evaluate(predictions)
    print(f"Test RMSE: {rmse:.4f}")
    
    # Log metrics
    mlflow.log_metric("test_rmse", rmse)
    mlflow.log_param("best_rank", best_model.rank)
    mlflow.log_param("best_reg_param", best_model._java_obj.parent().getRegParam())
    
    # Log the model
    mlflow.spark.log_model(
        best_model,
        "als_model",
        registered_model_name="movielens_als"
    )
    
    # Generate recommendations for all users (top 10)
    user_recs = best_model.recommendForAllUsers(10)
    user_recs.write \
        .mode("overwrite") \
        .format("delta") \
        .saveAsTable("movielens_gold.user_recommendations")
    
    # Generate item similarities (for content-based fallback)
    item_factors = best_model.itemFactors
    item_factors.write \
        .mode("overwrite") \
        .format("delta") \
        .saveAsTable("movielens_gold.movie_embeddings")

# COMMAND ----------

# Display sample recommendations
user_recs_sample = spark.table("movielens_gold.user_recommendations").limit(5)
display(user_recs_sample)