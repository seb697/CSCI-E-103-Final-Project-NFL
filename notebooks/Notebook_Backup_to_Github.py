# Databricks notebook source
# MAGIC %md
# MAGIC ### **Notebook Backup to GitHub**
# MAGIC
# MAGIC This script automates the backup and synchronization of Databricks notebooks between the Databricks workspace and a designated GitHub repository. It exports notebooks from a specified source directory, creates or updates copies in a destination workspace directory, and automatically assigns the appropriate file extensions based on the notebook language (Python, SQL, Scala, or R).
# MAGIC
# MAGIC Using the GitHub REST API, the script compares notebook contents with existing repository files to identify new, modified, and obsolete notebooks. All detected changes are consolidated into a single Git commit and pushed to the specified GitHub branch. It also includes secure authentication through Databricks Secrets, retry handling for temporary API failures, and branch consistency checks to prevent conflicts during synchronization.
# MAGIC
# MAGIC Overall, this solution provides an automated and efficient approach to notebook backup, version control, and synchronization, ensuring that the latest Databricks notebook versions are maintained in GitHub while preserving their change history.

# COMMAND ----------

## Notebook backup to Github 


from databricks.sdk import WorkspaceClient
from databricks.sdk.service.workspace import ExportFormat, ImportFormat
import requests
import base64
import time
from urllib.parse import quote

# Configuration

w = WorkspaceClient()

SOURCE_PATH = "/Workspace/Shared/final_project_group_8"

DESTINATION_PATH = (
    "/Workspace/Shared/final_project_group_8/"
    "CSCI-E-103-Final-Project-NFL/notebooks"
)

GITHUB_OWNER = "seb697"
GITHUB_REPO = "CSCI-E-103-Final-Project-NFL"
GITHUB_BRANCH = "main"
GITHUB_PATH = "notebooks"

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

LANGUAGE_EXTENSIONS = {
    "PYTHON": ".py",
    "SQL": ".sql",
    "SCALA": ".scala",
    "R": ".r"
}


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


# Check whether a Databricks object exists

def get_existing_object(path):

    try:

        return w.workspace.get_status(path)

    except Exception as e:

        error_code = str(
            getattr(e, "error_code", "")
        )

        error_class = e.__class__.__name__

        if (
            error_code in [
                "RESOURCE_DOES_NOT_EXIST",
                "NOT_FOUND"
            ]
            or error_class == "ResourceDoesNotExist"
        ):

            return None

        raise


# Get the correct GitHub filename extension

def get_github_filename(notebook_name, language):

    extension = LANGUAGE_EXTENSIONS.get(
        str(language).upper(),
        ".txt"
    )

    if notebook_name.lower().endswith(extension):
        return notebook_name

    return notebook_name + extension


# Read an existing GitHub file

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


# Copy notebooks from Databricks

print("Starting Databricks notebook synchronization...")

w.workspace.mkdirs(DESTINATION_PATH)

copied_files = []

github_files = {}

obsolete_paths = []

for item in w.workspace.list(SOURCE_PATH):

    if item.object_type.value != "NOTEBOOK":
        continue

    notebook_name = item.path.rstrip("/").split("/")[-1]

    destination = f"{DESTINATION_PATH}/{notebook_name}"

    language = (
        item.language.value
        if item.language
        else "PYTHON"
    )

    print(f"\nProcessing: {notebook_name}")

    # Export source notebook

    exported = w.workspace.export(
        path=item.path,
        format=ExportFormat.SOURCE
    )

    # Check destination object

    existing = get_existing_object(destination)

    if existing is not None:

        existing_type = existing.object_type.value

        print(f"Existing object type: {existing_type}")

        if existing_type != "NOTEBOOK":

            print(
                f"Removing conflicting FILE: {destination}"
            )

            w.workspace.delete(destination)

    else:

        print(
            "Destination does not exist. "
            "Creating new notebook."
        )

    # Import notebook into Databricks

    w.workspace.import_(
        path=destination,
        content=exported.content,
        format=ImportFormat.SOURCE,
        language=item.language,
        overwrite=True
    )

    copied_files.append(notebook_name)

    print(f"Successfully copied: {notebook_name}")

    # Prepare correctly named GitHub file

    github_filename = get_github_filename(
        notebook_name,
        language
    )

    github_path = f"{GITHUB_PATH}/{github_filename}"

    notebook_content = base64.b64decode(
        exported.content
    ).decode("utf-8")

    github_files[github_path] = notebook_content

    # Identify obsolete extensionless GitHub file

    old_github_path = f"{GITHUB_PATH}/{notebook_name}"

    if old_github_path != github_path:

        obsolete_paths.append(old_github_path)


print("\nDatabricks notebook copying completed.")


# Synchronize notebooks with GitHub

if not copied_files:

    print("No notebooks found. Nothing to push.")

else:

    print(
        f"\nPrepared {len(github_files)} notebooks for GitHub."
    )

    # Get latest GitHub branch commit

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

    # Read existing GitHub files

    existing_files = {}

    for path in github_files:

        existing_files[path] = get_github_file(path)

    # Identify changed notebooks

    changed_files = {

        path: content

        for path, content in github_files.items()

        if existing_files.get(path) != content

    }

    # Identify old extensionless files that must be deleted

    deleted_files = []

    for path in obsolete_paths:

        existing_content = get_github_file(path)

        if existing_content is not None:

            deleted_files.append(path)

    print(
        f"\nNew or updated notebooks: {len(changed_files)}"
    )

    print(
        f"Obsolete files to delete: {len(deleted_files)}"
    )

    if not changed_files and not deleted_files:

        print(
            "\nNo changes detected. "
            "GitHub is already up to date."
        )

    else:

        # Create GitHub tree

        tree_items = []

        for path, content in changed_files.items():

            tree_items.append({

                "path": path,

                "mode": "100644",

                "type": "blob",

                "content": content

            })

        # Delete obsolete extensionless files

        for path in deleted_files:

            tree_items.append({

                "path": path,

                "mode": "100644",

                "type": "blob",

                "sha": None

            })

        tree_response = github_request(
            "POST",
            f"{API_URL}/git/trees",
            json={
                "base_tree": base_tree_sha,
                "tree": tree_items
            }
        )

        new_tree_sha = (
            tree_response.json()["sha"]
        )

        # Create GitHub commit

        new_commit_response = github_request(
            "POST",
            f"{API_URL}/git/commits",
            json={

                "message": (
                    "Automated Databricks notebook update"
                ),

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
                "GitHub main branch changed during "
                "synchronization. Rerun the job."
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
            "\nSuccessfully committed and pushed "
            "notebooks to GitHub."
        )

        if changed_files:

            print("\nAdded or updated notebooks:")

            for path in changed_files:
                print(f"  {path}")

        if deleted_files:

            print("\nDeleted obsolete files:")

            for path in deleted_files:
                print(f"  {path}")


print(
    "\nDatabricks to GitHub synchronization completed."
)
