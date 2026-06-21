ratings_df = spark.read \
    .option("header", "true") \
    .option("inferSchema", "true") \
    .csv("/tmp/movielens/ml-25m/ratings.csv")

ratings_df.write \
    .mode("overwrite") \
    .saveAsTable("bronze.ratings_raw")