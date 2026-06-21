<div align="center">

# 🎬 End-to-End Movie Recommender System on Databricks

[![Databricks](https://img.shields.io/badge/Databricks-FF3621?style=for-the-badge&logo=databricks&logoColor=white)](https://databricks.com)
[![Apache Spark](https://img.shields.io/badge/Apache%20Spark-E25A1C?style=for-the-badge&logo=apachespark&logoColor=white)](https://spark.apache.org)
[![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org)
[![Delta Lake](https://img.shields.io/badge/Delta%20Lake-00ADD8?style=for-the-badge&logo=delta&logoColor=white)](https://delta.io)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)

**A production-grade, cloud-native recommendation system built end-to-end on the Databricks Lakehouse Platform.**  
From raw data ingestion to GenAI-powered explanations — deployed as a Databricks Asset Bundle.

[Architecture](#architecture) · [Features](#features) · [Getting Started](#getting-started) · [Pipeline Phases](#pipeline-phases) · [MLOps](#mlops--cicd)

</div>

---

## Overview

This project demonstrates a **complete MLOps lifecycle** for a movie recommendation system, using the [MovieLens 25M](https://grouplens.org/datasets/movielens/25m/) dataset. It showcases real-world data engineering and machine learning engineering patterns on the **Databricks Lakehouse Platform**, including:

- **Medallion Architecture** (Bronze / Silver / Gold) with Delta Lake
- **Collaborative Filtering** via Spark MLlib ALS
- **Databricks Feature Store** for reusable, governed features
- **MLflow** for experiment tracking, model registry, and serving
- **GenAI explanations** using LLMs via Databricks Model Serving
- **Semantic similarity search** with Databricks Vector Search
- **Real-time streaming** with Structured Streaming
- **Delta Live Tables (DLT)** for pipeline orchestration & data quality
- **Automated model retraining** with drift detection
- **CI/CD** via Databricks Asset Bundles (DABs)

---

## Architecture

![Architecture Diagram](assets/architecture.png)

The system follows a **layered Lakehouse architecture**:

| Layer | Description |
|-------|-------------|
| **Bronze** | Raw ingestion of MovieLens ratings, movies, tags, and genome data into Delta Tables |
| **Silver** | Cleaned, enriched user & movie feature tables — joined with TMDB metadata |
| **Gold** | ALS-generated embeddings, top-N recommendations, Feature Store, monitoring metrics |
| **Serving** | MLflow Model Registry endpoint + GenAI explanation layer + Vector Search |

---

## Features

- 🏗️ **Medallion Architecture** — Bronze, Silver, Gold Delta Lake tables
- 🤖 **ALS Collaborative Filtering** — Spark MLlib with hyperparameter tuning
- 🧠 **GenAI Explanations** — LLM-generated natural language recommendation rationale
- 🔍 **Semantic Vector Search** — Sentence embeddings for content-based similarity
- 📡 **Real-Time Streaming** — Structured Streaming for live event processing
- 🏪 **Feature Store** — Centralized, versioned feature engineering
- 📊 **Monitoring Dashboard** — Model performance & data drift detection
- ♻️ **Auto-Retraining** — Scheduled retraining triggered by performance degradation
- 🚀 **DLT Pipelines** — Declarative ETL with built-in data quality checks
- 🔁 **CI/CD Ready** — Deployed via Databricks Asset Bundles

---

## Tech Stack

| Category | Technology |
|----------|-----------|
| Platform | Databricks (Serverless) |
| Storage | Delta Lake, DBFS |
| Processing | Apache Spark (PySpark) |
| ML Training | Spark MLlib (ALS) |
| Experiment Tracking | MLflow |
| Feature Management | Databricks Feature Store |
| GenAI / LLM | Databricks Model Serving (DBRX / OpenAI) |
| Vector Search | Databricks Vector Search |
| Streaming | Structured Streaming |
| Orchestration | Delta Live Tables (DLT), Databricks Workflows |
| Deployment | Databricks Asset Bundles (DABs) |
| Data Source | MovieLens 25M, TMDB API |

---

## Project Structure

```
end-to-end-recommender/
├── databricks.yml                   # Asset Bundle configuration
├── resources/
│   └── end_to_end_recommender_job.yml   # Databricks Job definition
├── src/
│   ├── 01_data_ingestion.py         # Bronze: Ingest MovieLens data
│   ├── 01_3_tmdb_metadata.py        # Bronze: TMDB API enrichment
│   ├── 02_silver_layer.py           # Silver: Feature engineering
│   ├── 03_als_model.py              # Gold: ALS collaborative filtering
│   ├── 04_feature_store.py          # Gold: Databricks Feature Store
│   ├── 05_model_serving.py          # Serving: MLflow endpoint deployment
│   ├── 06_genai_explanations.py     # GenAI: LLM recommendation explanations
│   ├── 07_streaming_pipeline.py     # Real-time: Structured Streaming
│   ├── 08_monitoring_dashboard.py   # MLOps: Performance monitoring
│   ├── 09_vector_search.py          # Search: Semantic similarity
│   ├── 10_dlt_pipeline.py           # Orchestration: Delta Live Tables
│   ├── 11_automated_retraining.py   # MLOps: Scheduled retraining
│   ├── 12_demo.py                   # End-to-end demo walkthrough
│   └── 13_mlops_infrastructure.py   # CI/CD & DAB configuration
└── assets/
    └── architecture.png             # System architecture diagram
```

---

## Getting Started

### Prerequisites

- [Databricks CLI v0.200+](https://docs.databricks.com/dev-tools/cli/databricks-cli.html) installed
- A Databricks workspace (Community Edition or paid tier)
- Python 3.9+

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/end-to-end-recommender.git
cd end-to-end-recommender
```

### 2. Authenticate with Databricks

```bash
databricks auth login
```

### 3. Validate the Bundle

```bash
databricks bundle validate
```

### 4. Deploy to Your Workspace

```bash
databricks bundle deploy
```

### 5. Run the Pipeline

```bash
databricks bundle run end_to_end_recommender_pipeline
```

---

## Pipeline Phases

| Phase | Notebook | Description |
|-------|----------|-------------|
| 1 | `01_data_ingestion.py` | Download & ingest MovieLens 25M into Bronze Delta Tables |
| 1.3 | `01_3_tmdb_metadata.py` | Enrich movie data with TMDB API metadata |
| 2 | `02_silver_layer.py` | Feature engineering — user & movie feature tables |
| 3 | `03_als_model.py` | Train ALS collaborative filtering model with MLflow tracking |
| 4 | `04_feature_store.py` | Publish features to Databricks Feature Store |
| 5 | `05_model_serving.py` | Deploy model to a REST serving endpoint |
| 6 | `06_genai_explanations.py` | Generate LLM-powered recommendation explanations |
| 7 | `07_streaming_pipeline.py` | Real-time event processing with Structured Streaming |
| 8 | `08_monitoring_dashboard.py` | Monitor model performance & data quality |
| 9 | `09_vector_search.py` | Build semantic similarity index with Vector Search |
| 10 | `10_dlt_pipeline.py` | Orchestrate full ETL with Delta Live Tables |
| 11 | `11_automated_retraining.py` | Scheduled retraining with drift detection |
| 12 | `12_demo.py` | End-to-end system demonstration |
| 13 | `13_mlops_infrastructure.py` | MLOps & CI/CD infrastructure setup |

---

## MLOps & CI/CD

This project is packaged as a **Databricks Asset Bundle**, enabling:

- **Environment promotion** — `dev` and `prod` targets in `databricks.yml`
- **Infrastructure as Code** — all jobs and resources defined in YAML
- **CI/CD integration** — bundle validate/deploy steps can plug into GitHub Actions or Azure DevOps

```yaml
# databricks.yml — target environments
targets:
  dev:
    mode: development
    default: true
  prod:
    mode: production
```

---

## Data Source

This project uses the **[MovieLens 25M Dataset](https://grouplens.org/datasets/movielens/25m/)** by GroupLens:
> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4: 25:1–25:19.

Movie metadata enrichment is provided by the **[TMDB API](https://www.themoviedb.org/documentation/api)**.

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

<div align="center">

Built with ❤️ on the **Databricks Lakehouse Platform**

</div>
