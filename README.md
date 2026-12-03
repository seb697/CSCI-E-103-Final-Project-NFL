
# NFL Big Data Bowl 2027 — Big Data Analytics Project

## Project Overview

This project develops a scalable data engineering and analytics pipeline for the NFL Big Data Bowl 2027. It uses Databricks and Apache Spark to ingest, transform, and analyze NFL-related datasets using a Medallion Architecture.

## Technology Stack

- Databricks
- Apache Spark / PySpark
- Delta Lake
- Unity Catalog
- Databricks Asset Bundles (DABs)
- GitHub and GitHub Actions (CI/CD)

## Project Architecture

The pipeline follows the Medallion Architecture:

1. Bronze: Ingests raw NFL datasets into Delta tables.
2. Silver: Cleans, transforms, and standardizes the data.
3. Gold: Produces analytics ready datasets for downstream analysis.
4. Incremental Processing: Demonstrates Auto Loader, Structured Streaming, and Delta Lake MERGE operations for incremental data ingestion and updates.

## Repository Structure

```text
.
├── databricks.yml
├── notebooks/
│   ├── 01_Bronze_ingestion.py
│   ├── 02_silver_data_transformation.py
│   ├── 03_gold_data_consumption.py
│   ├── 04_incremental_processing.py
│   ├── 05_baseline_model.py
│   └── 06_bi_dashboard_analytics.py
└── .github/
    └── workflows/
        └── databricks.yml
```

## Notebooks

| Notebook | Purpose |
|---|---|
| Bronze Ingestion | Loads raw NFL datasets |
| Silver Transformation | Cleans and transforms data |
| Gold Analytics | Creates analytics-ready tables |
| Incremental Processing | Demonstrates incremental ingestion and upserts |
| Baseline Model | Establishes a baseline analytical or predictive model |
| BI Dashboard Analytics | Supports reporting and visualization |

## Data Architecture

The project uses Delta Lake tables organized into Bronze, Silver, and Gold layers. Unity Catalog provides centralized data organization and governance.

## Deployment

The project uses Databricks Asset Bundles to validate and deploy project files to a Databricks workspace.

Validate the bundle:

databricks bundle validate -t dev

Deploy the bundle:

databricks bundle deploy -t dev

## CI/CD

A GitHub Actions workflow is configured to:

- Validate the Databricks Asset Bundle on pull requests and pushes to `main`.
- Deploy the bundle to the Databricks development target after changes are pushed to `main`.

GitHub Actions deployment requires configured Databricks authentication secrets.

## Project Goals

- Build a scalable NFL data engineering pipeline.
- Apply Medallion Architecture principles.
- Demonstrate batch and incremental data processing.
- Use Delta Lake for reliable data storage and upserts.
- Establish a foundation for analytics and modeling.

## Contributors

Add project team members here.
