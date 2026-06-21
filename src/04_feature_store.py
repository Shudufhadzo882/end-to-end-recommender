# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 4: Databricks Feature Store

# COMMAND ----------

from databricks.feature_store import FeatureStoreClient, FeatureLookup
from pyspark.sql.functions import monotonically_increasing_id
import mlflow

# Initialize Feature Store client
fs = FeatureStoreClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.1: Create Training Dataset with Feature Store

# COMMAND ----------

# Load feature tables
user_features = spark.table("movielens_silver.user_features")
movie_features = spark.table("movielens_silver.movie_features")
user_demographics = spark.table("movielens_silver.user_demographics")

# Create feature tables in Feature Store
fs.create_table(
    name="movielens_features.user_features",
    primary_keys=["userId"],
    schema=user_features.schema,
    description="User-level features for movie recommendation"
)

fs.create_table(
    name="movielens_features.movie_features",
    primary_keys=["movieId"],
    schema=movie_features.schema,
    description="Movie-level features for recommendation"
)

# Write data to feature tables
fs.write_table(
    name="movielens_features.user_features",
    df=user_features,
    mode="overwrite"
)

fs.write_table(
    name="movielens_features.movie_features",
    df=movie_features,
    mode="overwrite"
)

print("Feature tables created in Feature Store!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4.2: Build Training Dataset Using Feature Lookups

# COMMAND ----------

# Load ratings for training
ratings = spark.table("movielens_bronze.ratings")

# Create training dataset with feature lookups
training_set = fs.create_training_set(
    df=ratings.select("userId", "movieId", "rating"),
    feature_lookups=[
        FeatureLookup(
            table_name="movielens_features.user_features",
            lookup_key="userId"
        ),
        FeatureLookup(
            table_name="movielens_features.movie_features",
            lookup_key="movieId"
        )
    ],
    label="rating",
    exclude_columns=["userId", "movieId"]
)

# Get the training DataFrame
training_df = training_set.load_df()

# Log the training set
training_set.log_model(
    model=None,  # Will log the features only
    flavor=mlflow.sklearn,
    registered_model_name="movielens_training_features"
)

display(training_df.limit(5))