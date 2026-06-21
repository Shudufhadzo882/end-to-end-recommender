# Databricks notebook source
# MAGIC %md
# MAGIC # Phase 9: Vector Search for Semantic Similarity
# MAGIC
# MAGIC Build embeddings from movie metadata and use Vector Search for content-based recommendations

# COMMAND ----------

%pip install sentence-transformers

# COMMAND ----------

from sentence_transformers import SentenceTransformer
import numpy as np
from pyspark.sql.functions import col, udf, array, pandas_udf
from pyspark.sql.types import ArrayType, FloatType
import mlflow
import pandas as pd

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9.1: Generate Movie Content Embeddings

# COMMAND ----------

# Load pre-trained sentence transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Load enriched movie data
movies_enriched = spark.table("movielens_silver.movies_enriched")

# Sample of movies with TMDB overviews
movies_with_overviews = movies_enriched \
    .filter(col("overview").isNotNull()) \
    .select("movieId", "title", "genres", "overview", "director", "cast") \
    .limit(100)

# Collect to driver for embedding generation (small dataset)
movies_pd = movies_with_overviews.toPandas()

# Create rich text descriptions for embedding
def create_movie_description(row):
    """Create a rich text description combining all movie metadata"""
    parts = []
    
    if row['title']:
        parts.append(f"Title: {row['title']}")
    if row['genres']:
        parts.append(f"Genres: {row['genres']}")
    if row['overview']:
        parts.append(f"Plot: {row['overview']}")
    if row['director']:
        parts.append(f"Director: {row['director']}")
    if row['cast']:
        parts.append(f"Cast: {row['cast']}")
    
    return " | ".join(parts)

# Generate descriptions
movies_pd['description'] = movies_pd.apply(create_movie_description, axis=1)

# Generate embeddings
print("Generating embeddings...")
embeddings = model.encode(movies_pd['description'].tolist(), show_progress_bar=True)

# Add embeddings to DataFrame
movies_pd['embedding'] = embeddings.tolist()

# Convert back to Spark DataFrame
embeddings_df = spark.createDataFrame(movies_pd[['movieId', 'title', 'embedding']])

# Write to Delta table
embeddings_df.write \
    .mode("overwrite") \
    .format("delta") \
    .saveAsTable("movielens_gold.movie_content_embeddings")

print(f"Generated embeddings for {len(movies_pd)} movies")
display(embeddings_df.head(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9.2: Set Up Databricks Vector Search Index

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.vectorsearch import (
    VectorIndexType,
    EmbeddingSourceColumn,
    DeltaSyncVectorIndexSpec,
    EmbeddingVectorColumn
)

w = WorkspaceClient()

# Create a vector search endpoint
vector_endpoint_name = "movielens-embeddings"

try:
    w.vector_search_endpoints.create_endpoint(
        name=vector_endpoint_name,
        endpoint_type="STANDARD"
    )
    print(f"Created vector search endpoint: {vector_endpoint_name}")
except Exception as e:
    print(f"Endpoint may already exist: {e}")

# Wait for endpoint to be ready
import time
while True:
    endpoint = w.vector_search_endpoints.get_endpoint(vector_endpoint_name)
    if endpoint.endpoint_status.state == "ONLINE":
        print("Vector search endpoint is ready!")
        break
    print(f"Waiting... Status: {endpoint.endpoint_status.state}")
    time.sleep(10)

# COMMAND ----------

# Create vector index on our embeddings table
index_name = "movielens_gold.movie_embeddings_index"

try:
    w.vector_search_indexes.create_index(
        name=index_name,
        endpoint_name=vector_endpoint_name,
        primary_key="movieId",
        index_type=VectorIndexType.DELTA_SYNC,
        delta_sync_vector_index_spec=DeltaSyncVectorIndexSpec(
            source_table="movielens_gold.movie_content_embeddings",
            embedding_source_columns=[
                EmbeddingSourceColumn(
                    name="description",
                    embedding_model_endpoint_name="databricks-gte-large-en"  
                    # Use Databricks' hosted embedding model
                )
            ],
            pipeline_type="TRIGGERED"
        )
    )
    print(f"Created vector index: {index_name}")
except Exception as e:
    print(f"Index may already exist: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 9.3: Semantic Movie Search Function

# COMMAND ----------

class SemanticMovieSearch:
    """
    Semantic movie search using vector embeddings
    """
    
    def __init__(self, vector_endpoint_name, index_name):
        self.vector_endpoint = vector_endpoint_name
        self.index_name = index_name
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.w = WorkspaceClient()
        
    def search_by_description(self, query: str, n: int = 5) -> List[Dict]:
        """
        Search movies by natural language description
        """
        # Generate embedding for query
        query_embedding = self.model.encode(query).tolist()
        
        # Perform vector search
        results = self.w.vector_search_indexes.query_index(
            index_name=self.index_name,
            query_vector=query_embedding,
            num_results=n,
            columns=["movieId", "title", "description"]
        )
        
        # Format results
        movies = []
        for result in results.result.data_array:
            movies.append({
                "movieId": result[0],
                "title": result[1],
                "description": result[2][:200] + "..." if len(result[2]) > 200 else result[2],
                "similarity_score": result.metadata.get("score", 0.0)
            })
        
        return movies
    
    def search_similar_movies(self, movie_id: int, n: int = 5) -> Dict:
        """
        Find similar movies using content embeddings
        """
        # Get the movie's embedding from our table
        movie = spark.table("movielens_gold.movie_content_embeddings") \
            .filter(col("movieId") == movie_id) \
            .first()
        
        if not movie:
            return {"error": "Movie not found in embeddings table"}
        
        # Search using the movie's embedding
        results = self.w.vector_search_indexes.query_index(
            index_name=self.index_name,
            query_vector=movie.embedding,
            num_results=n + 1  # +1 to account for the movie itself
        )
        
        # Filter out the query movie itself
        similar_movies = []
        for result in results.result.data_array:
            if result[0] != movie_id:
                similar_movies.append({
                    "movieId": result[0],
                    "title": result[1],
                    "similarity_score": result.metadata.get("score", 0.0)
                })
        
        return {
            "source_movie": {
                "movieId": movie.movieId,
                "title": movie.title
            },
            "similar_movies": similar_movies[:n]
        }
    
    def hybrid_search(
        self, 
        query: str, 
        user_id: int, 
        n: int = 10,
        alpha: float = 0.7  # Weight between semantic (alpha) and collaborative (1-alpha)
    ) -> List[Dict]:
        """
        Hybrid search combining semantic similarity and collaborative filtering
        """
        # Get collaborative recommendations
        recommender = MovieRecommender()
        collab_recs = recommender.get_recommendations(user_id, n=20)
        
        # Get semantic recommendations
        semantic_recs = self.search_by_description(query, n=20)
        
        # Combine and re-rank
        combined_scores = {}
        
        # Add collaborative scores
        for i, rec in enumerate(collab_recs):
            movie_id = rec['movieId']
            # Convert rank to score (higher rank = lower score)
            collab_score = 1.0 / (i + 1)
            combined_scores[movie_id] = {
                'collab_score': collab_score,
                'semantic_score': 0.0,
                'movie_info': rec
            }
        
        # Add semantic scores
        for rec in semantic_recs:
            movie_id = rec['movieId']
            if movie_id in combined_scores:
                combined_scores[movie_id]['semantic_score'] = rec['similarity_score']
            else:
                combined_scores[movie_id] = {
                    'collab_score': 0.0,
                    'semantic_score': rec['similarity_score'],
                    'movie_info': rec
                }
        
        # Calculate hybrid scores
        for movie_id, scores in combined_scores.items():
            hybrid_score = (alpha * scores['semantic_score'] + 
                           (1 - alpha) * scores['collab_score'] * max(s['semantic_score'] for s in combined_scores.values()))
            scores['hybrid_score'] = hybrid_score
        
        # Sort by hybrid score
        sorted_results = sorted(
            combined_scores.items(), 
            key=lambda x: x[1]['hybrid_score'], 
            reverse=True
        )
        
        return [item[1]['movie_info'] for item in sorted_results[:n]]

# Initialize semantic search
semantic_search = SemanticMovieSearch(vector_endpoint_name, index_name)

# Test it
print("=== Semantic Search: 'Mind-bending sci-fi thriller with plot twists' ===\n")
results = semantic_search.search_by_description(
    "Mind-bending sci-fi thriller with plot twists", 
    n=5
)
for i, movie in enumerate(results, 1):
    print(f"{i}. {movie['title']} (Score: {movie['similarity_score']:.4f})")

print("\n=== Similar Movies to 'The Matrix' (movieId=2571) ===\n")
similar = semantic_search.search_similar_movies(2571, n=5)
for i, movie in enumerate(similar['similar_movies'], 1):
    print(f"{i}. {movie['title']} (Score: {movie['similarity_score']:.4f})")