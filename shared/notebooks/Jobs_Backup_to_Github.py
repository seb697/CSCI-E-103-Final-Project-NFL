# Databricks notebook source
# MAGIC %md
# MAGIC # Databricks Jobs Backup to GitHub
# MAGIC
# MAGIC ## Overview
# MAGIC
# MAGIC This notebook backs up Databricks job configurations by exporting them as individual JSON files and storing copies in both the Databricks Workspace and a GitHub repository.
# MAGIC
# MAGIC The backup process does not modify the original Databricks jobs or their configurations.
# MAGIC
# MAGIC ## 1. Retrieve Databricks Jobs
# MAGIC
# MAGIC - Connects to the Databricks workspace using the Databricks SDK.
# MAGIC - Retrieves all jobs accessible to the executing user or service principal.
# MAGIC - Sorts jobs alphabetically by job name.
# MAGIC - Displays the job ID, job name, and creator.
# MAGIC - Identifies the jobs that will be included in the backup.
# MAGIC
# MAGIC ## 2. Export Job Configurations
# MAGIC
# MAGIC - Retrieves the complete configuration of each job.
# MAGIC - Extracts job details, including tasks, dependencies, schedules, parameters, and compute configurations.
# MAGIC - Removes sensitive values such as passwords, tokens, and secrets from the backup copies.
# MAGIC - Converts each job configuration into JSON format.
# MAGIC - Uses the job name as the JSON filename.
# MAGIC - Adds a numeric suffix when multiple jobs have the same name.
# MAGIC
# MAGIC ## 3. Back Up to Databricks Workspace
# MAGIC
# MAGIC - Creates a dedicated `jobs` folder in the Databricks Workspace.
# MAGIC - Stores each job configuration as a separate JSON file.
# MAGIC - Preserves existing backup files by overwriting them with the latest configuration.
# MAGIC - Keeps the backup files separate from the original Databricks jobs.
# MAGIC
# MAGIC ## 4. Synchronize Backups with GitHub
# MAGIC
# MAGIC - Connects to the specified GitHub repository using a token stored in Databricks Secrets.
# MAGIC - Checks whether each JSON backup file already exists in GitHub.
# MAGIC - Compares existing files with the latest job configurations.
# MAGIC - Uploads new files and updates files whose configurations have changed.
# MAGIC - Avoids unnecessary GitHub commits when no changes are detected.
# MAGIC - Groups all file changes into a single GitHub commit.
# MAGIC - Includes retry handling for temporary GitHub API failures.
# MAGIC - Checks for concurrent changes to the GitHub branch before pushing the commit.
# MAGIC
# MAGIC ## 5. Backup Summary
# MAGIC
# MAGIC - Displays the total number of jobs retrieved.
# MAGIC - Reports the number of successfully backed-up jobs.
# MAGIC - Reports any failed backups.
# MAGIC - Displays the number of new or updated files pushed to GitHub.
# MAGIC - Provides a summary table showing the backup status of each job.
# MAGIC
# MAGIC ## Expected Backup Structure
# MAGIC
# MAGIC ### Databricks Workspace
# MAGIC
# MAGIC `/Workspace/Shared/final_project_group_8/CSCI-E-103-Final-Project-NFL/jobs/`
# MAGIC
# MAGIC ### GitHub Repository
# MAGIC
# MAGIC `CSCI-E-103-Final-Project-NFL/jobs/`
# MAGIC
# MAGIC Each job is stored as an individual JSON file using its job name.
# MAGIC
# MAGIC ## Important Notes
# MAGIC
# MAGIC - Original Databricks jobs and their configurations are not modified.
# MAGIC - Backup files are updated when job configurations change.
# MAGIC - Previous backup files are retained in GitHub version history.
# MAGIC - Obsolete backup files are not automatically deleted when jobs are removed or renamed in Databricks.
# MAGIC - Job permissions and access control lists are not separately backed up, they can be reconfigured if needed

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from pyspark.sql.types import (
    StructType,
    StructField,
    LongType,
    StringType
)


# Connect to Databricks

w = WorkspaceClient()


# Retrieve all jobs

print("Retrieving Databricks jobs...")

jobs = sorted(
    list(w.jobs.list(limit=100)),
    key=lambda j: (
        j.settings.name.lower()
        if j.settings and j.settings.name
        else ""
    )
)

print(f"Total jobs found: {len(jobs)}")


# Prepare job details

job_list = []

for job in jobs:

    job_name = (
        job.settings.name
        if job.settings and job.settings.name
        else f"job_{job.job_id}"
    )

    job_list.append({
        "job_id": int(job.job_id),
        "job_name": job_name,
        "creator": job.creator_user_name or "Unknown"
    })


# Display jobs that will be backed up

if job_list:

    job_schema = StructType([
        StructField("job_id", LongType(), True),
        StructField("job_name", StringType(), True),
        StructField("creator", StringType(), True)
    ])

    jobs_df = spark.createDataFrame(
        job_list,
        schema=job_schema
    )

    display(jobs_df)

else:

    print("No jobs found in this workspace.")

# COMMAND ----------

import requests
import json
import base64
import time
import re
from urllib.parse import quote

from databricks.sdk.service.workspace import ImportFormat

from pyspark.sql import Row
from pyspark.sql.types import (
    StructType,
    StructField,
    LongType,
    StringType
)


# Configuration

DESTINATION_BASE = (
    "/Workspace/Shared/final_project_group_8/"
    "CSCI-E-103-Final-Project-NFL"
)

DESTINATION_FOLDER = (
    f"{DESTINATION_BASE}/jobs"
)

GITHUB_OWNER = "seb697"
GITHUB_REPO = "CSCI-E-103-Final-Project-NFL"
GITHUB_BRANCH = "main"
GITHUB_PATH = "jobs"

GITHUB_TOKEN = dbutils.secrets.get(
    scope="github-secrets",
    key="github-token"
)

API_URL = (
    f"https://api.github.com/repos/"
    f"{GITHUB_OWNER}/{GITHUB_REPO}"
)

HEADERS = {
    "Authorization": f"Bearer {GITHUB_TOKEN}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
}


# Create Databricks backup folder

w.workspace.mkdirs(DESTINATION_FOLDER)

print(
    f"Databricks backup folder created: "
    f"{DESTINATION_FOLDER}"
)


# GitHub API request with retries

def github_request(method, url, **kwargs):

    for attempt in range(4):

        response = requests.request(
            method,
            url,
            headers=HEADERS,
            timeout=30,
            **kwargs
        )

        if response.status_code in [200, 201, 204]:
            return response

        if response.status_code in [429, 500, 502, 503, 504]:

            print(
                f"GitHub request failed: "
                f"{response.status_code}. "
                f"Retry {attempt + 1}/4"
            )

            time.sleep(2 ** attempt)
            continue

        response.raise_for_status()

    response.raise_for_status()


# Clean job names for use as filenames

def sanitize_filename(name):

    name = re.sub(
        r'[^\w.-]+',
        '_',
        str(name)
    )

    return name.strip("._")[:180] or "unnamed_job"


# Track filenames to avoid duplicates

used_filenames = set()


# Remove sensitive values from job configurations

SENSITIVE_KEYS = [
    "password",
    "passwd",
    "token",
    "secret",
    "client_secret",
    "private_key",
    "access_key",
    "api_key"
]


def redact_sensitive_values(data):

    if isinstance(data, dict):

        result = {}

        for key, value in data.items():

            key_lower = str(key).lower()

            is_sensitive = any(
                word in key_lower
                for word in SENSITIVE_KEYS
            )

            if key_lower.endswith("_scope"):
                is_sensitive = False

            if is_sensitive:

                if (
                    isinstance(value, str)
                    and "{{secrets/" in value.lower()
                ):
                    result[key] = value

                else:
                    result[key] = "[REDACTED]"

            else:

                result[key] = redact_sensitive_values(value)

        return result

    elif isinstance(data, list):

        return [
            redact_sensitive_values(item)
            for item in data
        ]

    return data


# Retrieve job configurations and prepare backups

github_files = {}

backup_results = []

for job in sorted(
    jobs,
    key=lambda j: (
        j.settings.name.lower()
        if j.settings and j.settings.name
        else "",
        j.job_id
    )
):

    job_id = job.job_id

    job_name = (
        job.settings.name
        if job.settings and job.settings.name
        else f"job_{job_id}"
    )

    try:

        # Retrieve complete job configuration

        job_details = w.jobs.get(
            job_id=int(job_id)
        )

        job_details = job_details.as_dict()

        # Remove pagination metadata

        job_details.pop("next_page_token", None)

        # Remove sensitive values

        job_details = redact_sensitive_values(
            job_details
        )

        # Prepare JSON backup

        backup_data = {
            "source_workspace": w.config.host,
            "job_id": int(job_id),
            "job_name": job_name,
            "job_definition": job_details
        }

        content = json.dumps(
            backup_data,
            indent=4,
            ensure_ascii=False,
            sort_keys=True,
            default=str
        )

        # Create filename using job name

        safe_name = sanitize_filename(job_name)

        filename = f"{safe_name}.json"

        # Handle duplicate job names

        counter = 2

        while filename.lower() in used_filenames:

            filename = f"{safe_name}_{counter}.json"

            counter += 1

        used_filenames.add(filename.lower())

        # Save job JSON in Databricks Workspace

        destination = (
            f"{DESTINATION_FOLDER}/{filename}"
        )

        encoded_content = base64.b64encode(
            content.encode("utf-8")
        ).decode("utf-8")

        w.workspace.import_(
            path=destination,
            content=encoded_content,
            format=ImportFormat.RAW,
            overwrite=True
        )

        print(
            f"Successfully backed up to Databricks: "
            f"{destination}"
        )

        # Prepare file for GitHub

        github_path = (
            f"{GITHUB_PATH}/{filename}"
        )

        github_files[github_path] = content

        backup_results.append({
            "job_id": job_id,
            "job_name": job_name,
            "status": "SUCCESS",
            "github_file": github_path,
            "error": None
        })

    except Exception as e:

        backup_results.append({
            "job_id": int(job_id),
            "job_name": job_name,
            "status": "FAILED",
            "github_file": None,
            "error": str(e)
        })

        print(
            f"Failed to back up job {job_id}: {str(e)}"
        )


print(
    f"\nTotal job files prepared: {len(github_files)}"
)


# Read existing GitHub files

def get_github_file(path):

    encoded_path = quote(path, safe="/")

    response = requests.get(
        f"{API_URL}/contents/{encoded_path}",
        headers=HEADERS,
        params={"ref": GITHUB_BRANCH},
        timeout=30
    )

    if response.status_code == 404:
        return None

    response.raise_for_status()

    file_data = response.json()

    if file_data.get("encoding") != "base64":
        raise RuntimeError(
            f"Unexpected GitHub file encoding: {path}"
        )

    return base64.b64decode(
        file_data["content"].replace("\n", "")
    ).decode("utf-8")


# Identify new or modified files

changed_files = {}

for path, content in github_files.items():

    existing_content = get_github_file(path)

    if existing_content != content:

        changed_files[path] = content


print(
    f"New or updated files: {len(changed_files)}"
)


# Synchronize changes with GitHub

if not changed_files:

    print(
        "No changes detected. "
        "GitHub is already up to date."
    )

else:

    print("Starting GitHub synchronization...")

    # Get latest GitHub commit

    ref_url = (
        f"{API_URL}/git/ref/heads/{GITHUB_BRANCH}"
    )

    update_ref_url = (
        f"{API_URL}/git/refs/heads/{GITHUB_BRANCH}"
    )

    ref_response = github_request(
        "GET",
        ref_url
    )

    latest_commit_sha = (
        ref_response.json()["object"]["sha"]
    )

    commit_response = github_request(
        "GET",
        f"{API_URL}/git/commits/{latest_commit_sha}"
    )

    base_tree_sha = (
        commit_response.json()["tree"]["sha"]
    )

    # Create GitHub tree

    tree_items = []

    for path, content in changed_files.items():

        tree_items.append({
            "path": path,
            "mode": "100644",
            "type": "blob",
            "content": content
        })

    tree_response = github_request(
        "POST",
        f"{API_URL}/git/trees",
        json={
            "base_tree": base_tree_sha,
            "tree": tree_items
        }
    )

    new_tree_sha = tree_response.json()["sha"]

    # Create GitHub commit

    new_commit_response = github_request(
        "POST",
        f"{API_URL}/git/commits",
        json={
            "message": "Automated Databricks jobs backup",
            "tree": new_tree_sha,
            "parents": [latest_commit_sha]
        }
    )

    new_commit_sha = (
        new_commit_response.json()["sha"]
    )

    # Check for concurrent branch updates

    latest_ref_response = github_request(
        "GET",
        ref_url
    )

    current_sha = (
        latest_ref_response.json()["object"]["sha"]
    )

    if current_sha != latest_commit_sha:

        raise RuntimeError(
            "GitHub branch changed during synchronization. "
            "Please rerun the backup."
        )

    # Push commit to GitHub

    github_request(
        "PATCH",
        update_ref_url,
        json={
            "sha": new_commit_sha,
            "force": False
        }
    )

    print(
        "\nSuccessfully pushed job backups to GitHub."
    )

    print("\nAdded or updated files:")

    for path in changed_files:
        print(f"  {path}")


# Display backup summary

successful = sum(
    r["status"] == "SUCCESS"
    for r in backup_results
)

failed = sum(
    r["status"] == "FAILED"
    for r in backup_results
)

print("\n" + "=" * 60)
print("DATABRICKS JOB BACKUP SUMMARY")
print("=" * 60)

print(f"Total jobs: {len(jobs)}")
print(f"Successful backups: {successful}")
print(f"Failed backups: {failed}")
print(f"GitHub files changed: {len(changed_files)}")

print("=" * 60)


# Display backup results

if backup_results:

    backup_schema = StructType([
        StructField("job_id", LongType(), True),
        StructField("job_name", StringType(), True),
        StructField("status", StringType(), True),
        StructField("github_file", StringType(), True),
        StructField("error", StringType(), True)
    ])

    backup_df = spark.createDataFrame(
        backup_results,
        schema=backup_schema
    )

    display(backup_df)


# Report failed backups

if failed > 0:

    raise RuntimeError(
        f"Job backup completed with {failed} failure(s)."
    )