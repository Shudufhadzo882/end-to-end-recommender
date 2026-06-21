# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 11: Automated Model Retraining Pipeline

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient
from datetime import datetime, timedelta
import json

class ModelRetrainingPipeline:
    """
    Automated pipeline for model retraining and deployment
    """
    
    def __init__(self):
        self.client = MlflowClient()
        self.model_name = "movielens_als"
        self.experiment_name = "/Shared/movielens-recommender"
        
    def check_retraining_trigger(self) -> bool:
        """
        Determine if model needs retraining based on:
        1. Data drift metrics
        2. Time since last training
        3. Model performance degradation
        """
        triggers = []
        
        # Check 1: Time since last training
        last_training = self._get_last_training_date()
        days_since_training = (datetime.now() - last_training).days
        
        if days_since_training > 7:
            triggers.append(f"Time-based: {days_since_training} days since last training")
        
        # Check 2: New data volume
        new_data_volume = spark.sql("""
            SELECT COUNT(*) as count 
            FROM movielens_bronze.ratings 
            WHERE rating_timestamp >= current_timestamp() - interval 7 days
        """).first()['count']
        
        if new_data_volume > 1000:
            triggers.append(f"New data: {new_data_volume} new ratings in last 7 days")
        
        # Check 3: Model performance degradation (simplified)
        current_model_rmse = self._get_current_model_rmse()
        if current_model_rmse and current_model_rmse > 1.0:  # Threshold
            triggers.append(f"Performance: RMSE {current_model_rmse:.3f} exceeds threshold")
        
        if triggers:
            print("Retraining triggers detected:")
            for trigger in triggers:
                print(f"  - {trigger}")
            return True
        
        return False
    
    def retrain_model(self, hyperparameters=None):
        """
        Execute the full retraining pipeline
        """
        if hyperparameters is None:
            hyperparameters = {
                "rank": [10, 50, 100],
                "maxIter": [10, 20],
                "regParam": [0.01, 0.1, 0.5]
            }
        
        print(f"Starting model retraining at {datetime.now()}")
        
        # Start MLflow run
        with mlflow.start_run(run_name=f"retrain_{datetime.now().strftime('%Y%m%d_%H%M')}"):
            
            # Load latest data
            ratings = spark.table("movielens_bronze.ratings")
            
            # Split data by time
            latest_timestamp = ratings.agg(max("rating_timestamp")).first()[0]
            train_cutoff = latest_timestamp - timedelta(days=7)
            
            train_ratings = ratings.filter(col("rating_timestamp") <= train_cutoff)
            test_ratings = ratings.filter(col("rating_timestamp") > train_cutoff)
            
            print(f"Training on {train_ratings.count():,} ratings")
            print(f"Testing on {test_ratings.count():,} ratings")
            
            # Train model with hyperparameter tuning
            from pyspark.ml.recommendation import ALS
            from pyspark.ml.evaluation import RegressionEvaluator
            from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
            
            als = ALS(
                userCol="userId",
                itemCol="movieId",
                ratingCol="rating",
                coldStartStrategy="drop",
                nonnegative=True
            )
            
            param_grid = ParamGridBuilder() \
                .addGrid(als.rank, hyperparameters["rank"]) \
                .addGrid(als.maxIter, hyperparameters["maxIter"]) \
                .addGrid(als.regParam, hyperparameters["regParam"]) \
                .build()
            
            evaluator = RegressionEvaluator(
                metricName="rmse",
                labelCol="rating",
                predictionCol="prediction"
            )
            
            cv = CrossValidator(
                estimator=als,
                estimatorParamMaps=param_grid,
                evaluator=evaluator,
                numFolds=3,
                parallelism=4
            )
            
            cv_model = cv.fit(train_ratings)
            best_model = cv_model.bestModel
            
            # Evaluate on test set
            predictions = best_model.transform(test_ratings)
            test_rmse = evaluator.evaluate(predictions)
            
            # Compare with current model
            current_rmse = self._get_current_model_rmse()
            
            if current_rmse and test_rmse >= current_rmse:
                print(f"New model RMSE ({test_rmse:.4f}) not better than current ({current_rmse:.4f})")
                print("Aborting deployment")
                return
            
            # Log metrics
            mlflow.log_metric("test_rmse", test_rmse)
            mlflow.log_param("best_rank", best_model.rank)
            mlflow.log_param("best_reg_param", best_model._java_obj.parent().getRegParam())
            mlflow.log_param("train_ratings_count", train_ratings.count())
            mlflow.log_param("test_ratings_count", test_ratings.count())
            
            # Log the model
            mlflow.spark.log_model(
                best_model,
                "als_model",
                registered_model_name=self.model_name
            )
            
            # Transition to staging
            latest_version = self.client.get_latest_versions(
                self.model_name, stages=["None"]
            )[0].version
            
            self.client.transition_model_version_stage(
                name=self.model_name,
                version=latest_version,
                stage="Staging"
            )
            
            print(f"Model version {latest_version} registered and moved to Staging")
            
            # Run validation tests before production deployment
            if self._validate_model(best_model, test_ratings):
                # Promote to production
                self.client.transition_model_version_stage(
                    name=self.model_name,
                    version=latest_version,
                    stage="Production",
                    archive_existing_versions=True
                )
                print(f"Model version {latest_version} promoted to Production!")
                
                # Update serving endpoint
                self._update_serving_endpoint(latest_version)
            else:
                print("Model validation failed. Keeping in Staging.")
    
    def _validate_model(self, model, test_ratings):
        """
        Run validation checks on the model
        """
        validation_results = []
        
        # Check 1: Coverage (percentage of users with recommendations)
        predictions = model.transform(test_ratings)
        total_users = test_ratings.select("userId").distinct().count()
        users_with_preds = predictions.select("userId").distinct().count()
        coverage = users_with_preds / total_users
        
        validation_results.append({
            "check": "user_coverage",
            "value": coverage,
            "passed": coverage >= 0.8
        })
        
        # Check 2: Prediction distribution
        pred_stats = predictions.select("prediction").describe().collect()
        pred_mean = float([r for r in pred_stats if r['summary'] == 'mean'][0]['prediction'])
        
        validation_results.append({
            "check": "prediction_mean_range",
            "value": pred_mean,
            "passed": 2.0 <= pred_mean <= 5.0
        })
        
        # Check 3: No NaN predictions
        nan_count = predictions.filter(col("prediction").isNaN()).count()
        
        validation_results.append({
            "check": "no_nan_predictions",
            "value": nan_count,
            "passed": nan_count == 0
        })
        
        # Log validation results
        for result in validation_results:
            status = "✅" if result["passed"] else "❌"
            print(f"{status} {result['check']}: {result['value']}")
        
        # All checks must pass
        return all(result["passed"] for result in validation_results)
    
    def _get_last_training_date(self):
        """Get the date of the last model training"""
        try:
            experiments = self.client.search_experiments(
                filter_string=f"name = '{self.experiment_name}'"
            )
            if experiments:
                experiment_id = experiments[0].experiment_id
                runs = self.client.search_runs(
                    experiment_ids=[experiment_id],
                    order_by=["start_time DESC"],
                    max_results=1
                )
                if runs:
                    return datetime.fromtimestamp(runs[0].info.start_time / 1000)
        except:
            pass
        
        return datetime.now() - timedelta(days=365)  # Default to 1 year ago
    
    def _get_current_model_rmse(self):
        """Get RMSE of the current production model"""
        try:
            production_models = self.client.get_latest_versions(
                self.model_name, stages=["Production"]
            )
            if production_models:
                run_id = production_models[0].run_id
                run = self.client.get_run(run_id)
                return run.data.metrics.get("test_rmse", None)
        except:
            pass
        
        return None
    
    def _update_serving_endpoint(self, model_version):
        """Update the serving endpoint with the new model version"""
        from databricks.sdk import WorkspaceClient
        from databricks.sdk.service.serving import ServedEntity, EndpointCoreConfigInput
        
        w = WorkspaceClient()
        endpoint_name = "movielens-recommender-endpoint"
        
        try:
            w.serving_endpoints.update_config(
                name=endpoint_name,
                served_entities=[
                    ServedEntity(
                        entity_name=self.model_name,
                        entity_version=model_version,
                        workload_size="Small",
                        scale_to_zero_enabled=True
                    )
                ]
            )
            print(f"Updated serving endpoint {endpoint_name} to version {model_version}")
        except Exception as e:
            print(f"Error updating endpoint: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11.2: Schedule Automated Retraining

# COMMAND ----------

# This would be set up as a Databricks Job with a schedule
# For demonstration, we'll run it manually

pipeline = ModelRetrainingPipeline()

# Check if retraining is needed
if pipeline.check_retraining_trigger():
    print("\nStarting retraining pipeline...")
    pipeline.retrain_model(hyperparameters={
        "rank": [50, 100],
        "maxIter": [10],
        "regParam": [0.1, 0.5]
    })
else:
    print("\nNo retraining needed at this time")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 11.3: Create Databricks Job Configuration
# MAGIC
# MAGIC To automate this, create a Databricks Job with:
# MAGIC - **Schedule:** Daily at 2 AM
# MAGIC - **Task:** Run `12_Model_Retraining` notebook
# MAGIC - **Cluster:** Job cluster (terminate after completion)
# MAGIC - **Alerts:** Email on failure
# MAGIC - **Parameters:** 
# MAGIC   - `auto_deploy`: true
# MAGIC   - `min_improvement`: 0.05