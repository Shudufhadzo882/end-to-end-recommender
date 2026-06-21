# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 1.3: TMDB Movie Metadata Enrichment
# MAGIC
# MAGIC Fetch additional movie metadata from TMDB API (director, cast, plot, budget, etc.)

# COMMAND ----------

%pip install tmdbsimple requests

# COMMAND ----------

import tmdbsimple as tmdb
import requests
import time
from pyspark.sql.functions import col, udf, explode, array_join
from pyspark.sql.types import StringType, FloatType, IntegerType, StructType, StructField
import json

# You need to get a free API key from https://www.themoviedb.org/settings/api
# Store it in Databricks secrets: databricks secrets create-scope movielens
# databricks secrets put-secret movielens tmdb_api_key

tmdb_api_key = dbutils.secrets.get(scope="movielens", key="tmdb_api_key")
tmdb.API_KEY = tmdb_api_key

# COMMAND ----------

# For demo purposes, we'll use a sample approach: parse the title to extract
# the movie name and year, then search TMDB
# In production, you'd have proper movie IDs or use a mapping

def search_movie_tmdb(title_with_year):
    """
    Parse MovieLens title (e.g., 'Toy Story (1995)') and search TMDB.
    Returns JSON string of movie metadata.
    """
    import re
    
    # Extract title and year
    match = re.match(r'(.+)\s\((\d{4})\)', title_with_year)
    if not match:
        return None
    
    title = match.group(1).strip()
    year = match.group(2)
    
    search = tmdb.Search()
    try:
        response = search.movie(query=title, year=year)
        if search.results:
            # Get the first result
            movie_id = search.results[0]['id']
            
            # Get detailed movie info
            movie = tmdb.Movies(movie_id)
            details = movie.info(append_to_response='credits')
            
            # Extract relevant fields
            result = {
                'tmdb_id': movie_id,
                'overview': details.get('overview', ''),
                'popularity': details.get('popularity', 0.0),
                'vote_average': details.get('vote_average', 0.0),
                'vote_count': details.get('vote_count', 0),
                'runtime': details.get('runtime', 0),
                'budget': details.get('budget', 0),
                'revenue': details.get('revenue', 0),
                'release_date': details.get('release_date', ''),
                'director': '',
                'cast': [],
                'poster_path': details.get('poster_path', '')
            }
            
            # Get director from credits
            if 'credits' in details and 'crew' in details['credits']:
                directors = [c['name'] for c in details['credits']['crew'] 
                           if c['job'] == 'Director']
                if directors:
                    result['director'] = directors[0]
            
            # Get top 5 cast members
            if 'credits' in details and 'cast' in details['credits']:
                result['cast'] = [c['name'] for c in details['credits']['cast'][:5]]
            
            return json.dumps(result)
    except Exception as e:
        print(f"Error fetching {title_with_year}: {str(e)}")
        return None
    
    return None

# COMMAND ----------

# MAGIC %md
# MAGIC ### For a demo: Enrich top 100 movies (in production, you'd do all 62,000)
# MAGIC TMDB has rate limits (40 requests/10 seconds), so we'll sample for demonstration

# COMMAND ----------

# Get top movies by rating count for enrichment
top_movies = spark.sql("""
    SELECT movieId, title
    FROM movielens_bronze.movies
    WHERE movieId IN (
        SELECT movieId 
        FROM movielens_bronze.ratings 
        GROUP BY movieId 
        ORDER BY COUNT(*) DESC 
        LIMIT 100
    )
""")

# Collect to driver for API calls (small dataset)
top_movies_list = top_movies.collect()

# Fetch TMDB data for each movie
enriched_movies = []
for row in top_movies_list:
    metadata_json = search_movie_tmdb(row['title'])
    if metadata_json:
        metadata = json.loads(metadata_json)
        enriched_movies.append((
            row['movieId'],
            metadata.get('tmdb_id'),
            metadata.get('overview', ''),
            metadata.get('popularity', 0.0),
            metadata.get('vote_average', 0.0),
            metadata.get('runtime', 0),
            metadata.get('budget', 0),
            metadata.get('revenue', 0),
            metadata.get('release_date', ''),
            metadata.get('director', ''),
            ','.join(metadata.get('cast', [])),
            metadata.get('poster_path', '')
        ))
    time.sleep(0.25)  # Rate limiting
    
    if len(enriched_movies) % 10 == 0:
        print(f"Enriched {len(enriched_movies)} movies...")

# COMMAND ----------

# Create enriched movies DataFrame
enriched_schema = StructType([
    StructField("movieId", IntegerType(), True),
    StructField("tmdb_id", IntegerType(), True),
    StructField("overview", StringType(), True),
    StructField("tmdb_popularity", FloatType(), True),
    StructField("tmdb_vote_average", FloatType(), True),
    StructField("runtime", IntegerType(), True),
    StructField("budget", IntegerType(), True),
    StructField("revenue", IntegerType(), True),
    StructField("release_date", StringType(), True),
    StructField("director", StringType(), True),
    StructField("cast", StringType(), True),
    StructField("poster_path", StringType(), True)
])

enriched_movies_df = spark.createDataFrame(enriched_movies, schema=enriched_schema)

# Join with original movies data
movies_enriched_df = spark.table("movielens_bronze.movies") \
    .join(enriched_movies_df, "movieId", "left")

# Write to Silver layer
movies_enriched_df.write \
    .mode("overwrite") \
    .format("delta") \
    .saveAsTable("movielens_silver.movies_enriched")

print(f"Enriched {len(enriched_movies)} movies with TMDB metadata")
display(movies_enriched_df.filter("overview IS NOT NULL").limit(10))