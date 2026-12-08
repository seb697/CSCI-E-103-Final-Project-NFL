# Databricks notebook source
# MAGIC %md
# MAGIC This first cell code is required because Utility Catalog has a limit of number of tables it can save so we can't have several days backup within the current configuration. Ideally we would truncate old backups kept after a specific period agreed on with business team.

# COMMAND ----------

catalog = "final_project_group_8"
schema = "nfl_big_data_bowl_2027_backup"

tables = spark.sql(f"""
    SELECT TABLE_NAME
    FROM `{catalog}`.INFORMATION_SCHEMA.TABLES
    WHERE TABLE_SCHEMA = '{schema}'
      AND TABLE_TYPE = 'MANAGED'
      AND TABLE_NAME != 'backup_run_log'
""").collect()

print(f"Tables to delete: {len(tables)}")

for row in tables:
    name = row["TABLE_NAME"]
    spark.sql(f"""
        DROP TABLE IF EXISTS `{catalog}`.`{schema}`.`{name}`
    """)
    print(f"Deleted: {name}")

print("All managed tables in the backup schema have been deleted.")

# COMMAND ----------

# MAGIC %md
# MAGIC ### **Notebook 09 – Automated Backup**
# MAGIC
# MAGIC Notebook 09 automates daily backups of the NFL Big Data Bowl 2027 project in Databricks.
# MAGIC
# MAGIC It automatically discovers and backs up resources across the `nfl_big_data_bowl_2027`, `bi_secure`, and `default` schemas.
# MAGIC
# MAGIC The notebook protects four main types of resources:
# MAGIC
# MAGIC - **Delta tables:** Uses Deep Clone to create timestamped table snapshots.
# MAGIC - **Views:** Saves SQL definitions so they can be recreated.
# MAGIC - **Volumes:** Copies files and preserves directory structures.
# MAGIC - **MLflow model:** Backs up model metadata, version information, and artifacts for `nfl_wr_separation_model`.
# MAGIC
# MAGIC Each backup receives a unique timestamped folder. The notebook also generates a JSON manifest and records backup results in a Delta audit table.
# MAGIC
# MAGIC Finally, it produces a summary of successful, partial, skipped, and failed operations. If any backup is incomplete, the notebook raises an error so the Databricks Job identifies the run as unsuccessful.
# MAGIC
# MAGIC **Limitation:** Backups are currently stored within the same Databricks environment. Independent cloud storage backup is a planned future enhancement.

# COMMAND ----------


import os
import json
import shutil
import logging
import tempfile
from datetime import datetime, timezone

import mlflow
from mlflow import MlflowClient

from pyspark.sql import types as T


# Configuration

CATALOG = "final_project_group_8"

SOURCE_SCHEMAS = [
    "nfl_big_data_bowl_2027",
    "bi_secure",
    "default"
]

BACKUP_SCHEMA = "nfl_big_data_bowl_2027_backup"
BACKUP_VOLUME = "project_backup_volume"

MODEL_NAME = (
    "final_project_group_8."
    "nfl_big_data_bowl_2027."
    "nfl_wr_separation_model"
)

BACKUP_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
BACKUP_TIMESTAMP = datetime.now(timezone.utc).isoformat()

BACKUP_VOLUME_ROOT = (
    f"/Volumes/{CATALOG}/{BACKUP_SCHEMA}/{BACKUP_VOLUME}"
)

BACKUP_ROOT = f"{BACKUP_VOLUME_ROOT}/{BACKUP_ID}"

MANIFEST_PATH = f"{BACKUP_ROOT}/backup_manifest.json"

AUDIT_TABLE = f"{CATALOG}.{BACKUP_SCHEMA}.backup_run_log"

MODEL_BACKUP_ROOT = f"{BACKUP_ROOT}/models"

mlflow.set_registry_uri("databricks-uc")
mlflow_client = MlflowClient(registry_uri="databricks-uc")

results = []


# Logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("NFL_Weekly_Backup")


def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"{timestamp} {message}")


def quote_identifier(name):
    return f"`{name.replace('`', '``')}`"


def quote_table(catalog, schema, table):
    return (
        f"{quote_identifier(catalog)}."
        f"{quote_identifier(schema)}."
        f"{quote_identifier(table)}"
    )


def safe_name(name):
    return (
        name.replace(".", "_")
        .replace("/", "_")
        .replace(" ", "_")
    )


def record_result(
    object_type,
    object_name,
    status,
    destination=None,
    details=None
):
    results.append({
        "backup_id": BACKUP_ID,
        "timestamp": BACKUP_TIMESTAMP,
        "object_type": object_type,
        "object_name": object_name,
        "status": status,
        "destination": destination,
        "details": details
    })

    log(
        f"{status}: {object_type} "
        f"{object_name}"
        + (f" — {details}" if details else "")
    )


def normalize_tags(entity):
    tags = getattr(entity, "tags", None)

    if tags is None:
        return {}

    if isinstance(tags, dict):
        return tags

    normalized = {}

    try:
        for tag in tags:
            if isinstance(tag, dict):
                key = tag.get("key")
                value = tag.get("value")
            else:
                key = getattr(tag, "key", None)
                value = getattr(tag, "value", None)

            if key is not None:
                normalized[str(key)] = value

    except Exception:
        return {}

    return normalized


def normalize_aliases(entity):
    aliases = getattr(entity, "aliases", {})

    if callable(aliases):
        aliases = aliases()

    if isinstance(aliases, dict):
        return aliases

    try:
        return dict(aliases)
    except Exception:
        return {}


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w") as file:
        json.dump(data, file, indent=2, default=str)


# Backup infrastructure

log("Creating backup infrastructure...")

spark.sql(
    f"CREATE SCHEMA IF NOT EXISTS "
    f"{quote_identifier(CATALOG)}."
    f"{quote_identifier(BACKUP_SCHEMA)}"
)

spark.sql(
    f"CREATE VOLUME IF NOT EXISTS "
    f"{quote_identifier(CATALOG)}."
    f"{quote_identifier(BACKUP_SCHEMA)}."
    f"{quote_identifier(BACKUP_VOLUME)}"
)

os.makedirs(BACKUP_ROOT, exist_ok=True)
os.makedirs(MODEL_BACKUP_ROOT, exist_ok=True)


# Audit table

audit_schema = T.StructType([
    T.StructField("backup_id", T.StringType(), True),
    T.StructField("timestamp", T.StringType(), True),
    T.StructField("object_type", T.StringType(), True),
    T.StructField("object_name", T.StringType(), True),
    T.StructField("status", T.StringType(), True),
    T.StructField("destination", T.StringType(), True),
    T.StructField("details", T.StringType(), True)
])

spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {AUDIT_TABLE} (
        backup_id STRING,
        timestamp STRING,
        object_type STRING,
        object_name STRING,
        status STRING,
        destination STRING,
        details STRING
    )
    USING DELTA
""")


# Table and view discovery

def discover_tables_and_views(schema_name):
    log(f"Discovering tables and views in {schema_name}...")

    query = f"""
        SELECT TABLE_NAME, TABLE_TYPE
        FROM {quote_identifier(CATALOG)}.INFORMATION_SCHEMA.TABLES
        WHERE TABLE_SCHEMA = '{schema_name}'
        ORDER BY TABLE_NAME
    """

    return spark.sql(query).collect()


# View backup

def backup_view(schema_name, view_name):
    source = quote_table(CATALOG, schema_name, view_name)

    destination_folder = (
        f"{BACKUP_ROOT}/views/{schema_name}"
    )

    destination = (
        f"{destination_folder}/{safe_name(view_name)}.json"
    )

    try:
        os.makedirs(destination_folder, exist_ok=True)

        create_statement = spark.sql(
            f"SHOW CREATE TABLE {source}"
        ).collect()[0][0]

        write_json(destination, {
            "source": source,
            "create_statement": create_statement,
            "backup_timestamp": BACKUP_TIMESTAMP
        })

        record_result(
            "view",
            source,
            "SUCCESS",
            destination
        )

    except Exception as error:
        record_result(
            "view",
            source,
            "FAILED",
            destination,
            str(error)
        )


# Delta table backup

def backup_delta_table(schema_name, table_name):
    source = quote_table(CATALOG, schema_name, table_name)

    backup_table_name = (
        f"{safe_name(table_name)}_{BACKUP_ID}"
    )

    destination = quote_table(
        CATALOG,
        BACKUP_SCHEMA,
        backup_table_name
    )

    try:
        detail = spark.sql(
            f"DESCRIBE DETAIL {source}"
        ).first()

        table_format = detail["format"]

        if str(table_format).lower() != "delta":
            record_result(
                "table",
                source,
                "SKIPPED",
                details=f"Unsupported table format: {table_format}"
            )
            return

        spark.sql(
            f"CREATE TABLE {destination} "
            f"DEEP CLONE {source}"
        )

        record_result(
            "table",
            source,
            "SUCCESS",
            destination
        )

    except Exception as error:
        record_result(
            "table",
            source,
            "FAILED",
            destination,
            str(error)
        )


# Volume backup

def discover_volumes(schema_name):
    query = f"""
        SELECT VOLUME_NAME
        FROM {quote_identifier(CATALOG)}.INFORMATION_SCHEMA.VOLUMES
        WHERE VOLUME_SCHEMA = '{schema_name}'
        ORDER BY VOLUME_NAME
    """

    return spark.sql(query).collect()


def backup_volume(schema_name, volume_name):
    source_path = (
        f"/Volumes/{CATALOG}/{schema_name}/{volume_name}"
    )

    destination_path = (
        f"{BACKUP_ROOT}/volumes/"
        f"{schema_name}/{volume_name}"
    )

    try:
        if not os.path.exists(source_path):
            record_result(
                "volume",
                f"{schema_name}.{volume_name}",
                "FAILED",
                destination_path,
                "Source volume path does not exist"
            )
            return

        os.makedirs(destination_path, exist_ok=True)

        copied_files = 0

        for root, directories, files in os.walk(source_path):
            relative_path = os.path.relpath(root, source_path)

            target_folder = (
                destination_path
                if relative_path == "."
                else os.path.join(destination_path, relative_path)
            )

            os.makedirs(target_folder, exist_ok=True)

            for filename in files:
                source_file = os.path.join(root, filename)
                target_file = os.path.join(target_folder, filename)

                shutil.copy2(source_file, target_file)
                copied_files += 1

        record_result(
            "volume",
            f"{schema_name}.{volume_name}",
            "SUCCESS",
            destination_path,
            f"Copied {copied_files} files"
        )

    except Exception as error:
        record_result(
            "volume",
            f"{schema_name}.{volume_name}",
            "FAILED",
            destination_path,
            str(error)
        )


# Registered model backup

def backup_registered_model(model_name):
    log(f"Backing up model {model_name}...")

    model_folder = (
        f"{MODEL_BACKUP_ROOT}/{safe_name(model_name)}"
    )

    os.makedirs(model_folder, exist_ok=True)

    try:
        registered_model = (
            mlflow_client.get_registered_model(model_name)
        )

        model_metadata = {
            "name": registered_model.name,
            "description": registered_model.description,
            "creation_timestamp": registered_model.creation_timestamp,
            "last_updated_timestamp": registered_model.last_updated_timestamp,
            "tags": normalize_tags(registered_model),
            "aliases": normalize_aliases(registered_model)
        }

        write_json(
            f"{model_folder}/registered_model.json",
            model_metadata
        )

        version_summaries = list(
            mlflow_client.search_model_versions(
                f"name='{model_name}'"
            )
        )

        version_summaries.sort(
            key=lambda item: int(item.version)
        )

        version_results = []
        failed_versions = 0

        for version_summary in version_summaries:
            version_number = str(version_summary.version)

            version_folder = (
                f"{model_folder}/version_{version_number}"
            )

            os.makedirs(version_folder, exist_ok=True)

            version_metadata = None

            try:
                version = mlflow_client.get_model_version(
                    name=model_name,
                    version=version_number
                )

                version_metadata = {
                    "name": version.name,
                    "version": version.version,
                    "source": version.source,
                    "run_id": version.run_id,
                    "status": version.status,
                    "status_message": version.status_message,
                    "description": version.description,
                    "tags": normalize_tags(version),
                    "creation_timestamp": version.creation_timestamp,
                    "last_updated_timestamp": version.last_updated_timestamp
                }

                write_json(
                    f"{version_folder}/metadata.json",
                    version_metadata
                )

                # Use the registered model URI for artifact downloads.
                model_uri = (
                    f"models:/{model_name}/{version_number}"
                )

                artifact_destination = (
                    f"{version_folder}/artifacts"
                )

                with tempfile.TemporaryDirectory() as temp_dir:
                    downloaded_path = (
                        mlflow.artifacts.download_artifacts(
                            artifact_uri=model_uri,
                            dst_path=temp_dir
                        )
                    )

                    if os.path.isdir(downloaded_path):
                        shutil.copytree(
                            downloaded_path,
                            artifact_destination,
                            dirs_exist_ok=True
                        )
                    else:
                        os.makedirs(
                            artifact_destination,
                            exist_ok=True
                        )

                        shutil.copy2(
                            downloaded_path,
                            artifact_destination
                        )

                version_results.append({
                    "version": version_number,
                    "status": "SUCCESS",
                    "metadata_saved": True,
                    "artifacts_saved": True,
                    "artifact_uri": model_uri,
                    "destination": artifact_destination
                })

                record_result(
                    "model_version",
                    f"{model_name}/version_{version_number}",
                    "SUCCESS",
                    artifact_destination,
                    "Metadata and artifacts saved"
                )

            except Exception as error:
                failed_versions += 1

                version_status = (
                    "PARTIAL"
                    if version_metadata is not None
                    else "FAILED"
                )

                version_results.append({
                    "version": version_number,
                    "status": version_status,
                    "metadata_saved": version_metadata is not None,
                    "artifacts_saved": False,
                    "details": str(error)
                })

                record_result(
                    "model_version",
                    f"{model_name}/version_{version_number}",
                    version_status,
                    version_folder,
                    str(error)
                )

        write_json(
            f"{model_folder}/versions_manifest.json",
            version_results
        )

        if not version_summaries:
            model_status = "PARTIAL"
            model_details = "No model versions were discovered"

        elif failed_versions == len(version_summaries):
            model_status = "FAILED"
            model_details = (
                f"All {failed_versions} model versions had backup failures"
            )

        elif failed_versions > 0:
            model_status = "PARTIAL"
            model_details = (
                f"{failed_versions} of "
                f"{len(version_summaries)} versions had backup failures"
            )

        else:
            model_status = "SUCCESS"
            model_details = (
                f"All {len(version_summaries)} model versions backed up"
            )

        record_result(
            "registered_model",
            model_name,
            model_status,
            model_folder,
            model_details
        )

    except Exception as error:
        record_result(
            "registered_model",
            model_name,
            "FAILED",
            model_folder,
            str(error)
        )


# Run backups

for schema_name in SOURCE_SCHEMAS:

    try:
        objects = discover_tables_and_views(schema_name)

        log(
            f"Found {len(objects)} objects in {schema_name}"
        )

        for obj in objects:
            object_name = obj["TABLE_NAME"]
            object_type = str(obj["TABLE_TYPE"]).upper()

            if object_type == "VIEW":
                backup_view(schema_name, object_name)

            else:
                backup_delta_table(schema_name, object_name)

    except Exception as error:
        record_result(
            "schema_discovery",
            schema_name,
            "FAILED",
            details=str(error)
        )

    try:
        volumes = discover_volumes(schema_name)

        for volume in volumes:
            backup_volume(
                schema_name,
                volume["VOLUME_NAME"]
            )

    except Exception as error:
        record_result(
            "volume_discovery",
            schema_name,
            "FAILED",
            details=str(error)
        )


# Registered model backup

backup_registered_model(MODEL_NAME)


# Write backup manifest

manifest = {
    "backup_id": BACKUP_ID,
    "backup_timestamp": BACKUP_TIMESTAMP,
    "catalog": CATALOG,
    "source_schemas": SOURCE_SCHEMAS,
    "backup_schema": BACKUP_SCHEMA,
    "backup_volume": BACKUP_VOLUME,
    "backup_path": BACKUP_ROOT,
    "results": results
}

try:
    write_json(MANIFEST_PATH, manifest)
    log(f"Backup manifest saved to {MANIFEST_PATH}")

except Exception as error:
    record_result(
        "manifest",
        "backup_manifest.json",
        "FAILED",
        MANIFEST_PATH,
        str(error)
    )


# Write audit log

audit_rows = [
    (
        item["backup_id"],
        item["timestamp"],
        item["object_type"],
        item["object_name"],
        item["status"],
        item["destination"],
        item["details"]
    )
    for item in results
]

audit_failed = False

try:
    if audit_rows:
        audit_df = spark.createDataFrame(
            audit_rows,
            schema=audit_schema
        )

        audit_df.write.mode("append").saveAsTable(
            AUDIT_TABLE
        )

    log(f"Audit log saved to {AUDIT_TABLE}")

except Exception as error:
    audit_failed = True
    log(f"Failed to write backup audit log: {error}")


# Backup summary

success_count = sum(
    item["status"] == "SUCCESS"
    for item in results
)

partial_count = sum(
    item["status"] == "PARTIAL"
    for item in results
)

skipped_count = sum(
    item["status"] == "SKIPPED"
    for item in results
)

failed_count = sum(
    item["status"] == "FAILED"
    for item in results
)

log("=" * 50)
log(f"Backup ID: {BACKUP_ID}")
log(f"Backup path: {BACKUP_ROOT}")
log(f"SUCCESS: {success_count}")
log(f"PARTIAL: {partial_count}")
log(f"SKIPPED: {skipped_count}")
log(f"FAILED: {failed_count}")
log(f"AUDIT FAILED: {audit_failed}")
log("=" * 50)

if failed_count > 0 or partial_count > 0 or audit_failed:
    raise RuntimeError(
        f"Backup completed with {failed_count} failures "
        f"and {partial_count} partial results. "
        f"Review {AUDIT_TABLE} and the backup manifest."
    )

log("Weekly backup completed successfully.")
