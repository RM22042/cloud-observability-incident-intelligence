# Cloud Observability & Incident Intelligence Platform

An end-to-end data engineering and AI-powered platform that analyses cloud monitoring telemetry, detects unusual system behaviour, and generates evidence-based incident explanations using Machine Learning and Retrieval-Augmented Generation (RAG).

## Project Overview

Cloud applications generate large volumes of monitoring data. Identifying unusual behaviour and investigating potential incidents manually can be challenging.

This project builds a data pipeline that processes cloud telemetry, detects anomalies using Machine Learning, retrieves similar historical patterns, and uses a Large Language Model (LLM) to generate explanations grounded in telemetry evidence.

## Architecture

**Data Sources → ETL Pipeline → PostgreSQL → Machine Learning → RAG & LLM → FastAPI → React → Power BI**

## Technology Stack

| Component | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas |
| Database | PostgreSQL |
| Vector Search | pgvector |
| Machine Learning | Isolation Forest |
| Embeddings | Sentence Transformers |
| Generative AI | Ollama, Gemma |
| Retrieval | RAG, Hybrid Retrieval |
| Backend | FastAPI |
| Frontend | React.js, JavaScript, CSS |
| Analytics | Power BI |
| Version Control | Git, GitHub |

## Key Features

### 1. Data Engineering
- Acquired and validated Microsoft Cloud Monitoring Dataset.
- Processed 60 CSV telemetry files.
- Built Python ETL pipelines.
- Performed data cleaning, profiling and duplicate handling.
- Loaded processed telemetry into PostgreSQL staging tables.
- Created analytical tables for daily, hourly and incident-level analysis.

### 2. Machine Learning
- Implemented Isolation Forest for anomaly detection.
- Engineered rolling statistical and time-series features.
- Evaluated different contamination values.
- Selected a final model configuration with 0.02 contamination.

**Final model results:**
- Records analysed: 225,165
- Predicted anomalies: 4,206
- Precision: 0.3091
- Recall: 0.2868
- F1-score: 0.2975

### 3. AI-Powered Incident Intelligence
- Generated embeddings using Sentence Transformers.
- Stored vector embeddings using PostgreSQL pgvector.
- Implemented semantic and hybrid retrieval.
- Integrated the local Gemma model through Ollama.
- Generated incident explanations using retrieved telemetry evidence.

### 4. Incident Intelligence Assistant
- Developed a FastAPI backend.
- Integrated the RAG pipeline with the backend.
- Built an interactive React-based chat interface.
- Enabled users to ask questions about detected anomalies.

### 5. Power BI Dashboard
The dashboard includes:
- Total predicted anomalies
- Predicted anomalies by dataset
- Daily telemetry volume
- Anomaly distribution by dataset
- Yearly anomaly trend
- ML anomaly prediction details
- Candidate incident windows
- AI incident analysis context

## Power BI Dashboard

![Power BI Dashboard](screenshot/powerbi_dashboard.png)

## Dataset

**Source:** Microsoft Cloud Monitoring Dataset

https://github.com/microsoft/cloud-monitoring-dataset

The project uses historical cloud monitoring telemetry from multiple monitoring categories.

## Project Structure

```text
Cloud_Observability_Incident_Intelligence/
│
├── backend/
├── data/
│   └── validation_reports/
├── frontend/
├── notebooks/
├── src/
│   ├── ai/
│   └── ingestion/
├── Cloud_Observability_Incident_Intelligence.pbix
└── README.md
```

Raw and processed datasets are excluded from this repository.

## Important Notes

- The dataset contains historical telemetry, not live cloud monitoring data.
- Anomaly predictions indicate unusual patterns and do not automatically confirm incidents.
- AI-generated explanations are investigative assistance, not verified root-cause diagnoses.
- Model evaluation metrics depend on the dataset's available labels.

## Project Status

Core data engineering, machine learning, RAG integration, React/FastAPI application and Power BI dashboard have been implemented.

Hosting and deployment are planned as the next phase.

## Author

Ramya Madhuri Thippa

**Project Domain:** Data Engineering | Machine Learning | Generative AI | Data Analytics