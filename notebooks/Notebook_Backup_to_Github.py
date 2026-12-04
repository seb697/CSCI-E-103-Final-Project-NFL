# Databricks notebook source

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.workspace import ExportFormat, ImportFormat
import requests
import base64
import time

# Configuration

w = WorkspaceClient()

SOURCE_PATH = "/Workspace/Shared/final_project_group_8"
DESTINATION_PATH = "/Workspace/Shared/final_project_group_8/CSCI-E-103-Final-Project-NFL/notebooks"

GITHUB_OWNER = "seb697"
GITHUB_REPO = "CSCI-E-103-Final-Project-NFL"
GITHUB_BRANCH = "main"
GITHUB_PATH = "notebooks"

GITHUB_TOKEN = dbutils.secrets.get(
    scope="github-secrets",
    key="github-token"
)

API_URL = f"https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}"

HEADERS = {
    "Authorization": f"Bearer {GITHUB_TOKEN}",
    "Accept": "application/vnd.github+json",
    "X-GitHub-Api-Version": "2022-11-28"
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
            time.sleep(2 ** attempt)
            continue

        response.raise_for_status()

    response.raise_for_status()


# Copy notebooks from Databricks

w.workspace.mkdirs(DESTINATION_PATH)

copied_files = []

for item in w.workspace.list(SOURCE_PATH):

    if item.object_type.value != "NOTEBOOK":
        continue

    notebook_name = item.path.rstrip("/").split("/")[-1]

    exported = w.workspace.export(
        path=item.path,
        format=ExportFormat.SOURCE
    )

    w.workspace.import_(
        path=f"{DESTINATION_PATH}/{notebook_name}.py",
        content=exported.content,
        format=ImportFormat.SOURCE,
        language=item.language,
        overwrite=True
    )

    copied_files.append(notebook_name)

    print(f"Copied: {notebook_name}")

print("Notebook copying completed.")


# Export copied notebooks for GitHub

if not copied_files:

    print("No notebooks found. Nothing to push.")

else:

    github_files = {}

    for notebook_name in copied_files:

        workspace_path = f"{DESTINATION_PATH}/{notebook_name}.py"

        exported = w.workspace.export(
            path=workspace_path,
            format=ExportFormat.SOURCE
        )

        notebook_content = base64.b64decode(
            exported.content
        ).decode("utf-8")

        github_files[f"{GITHUB_PATH}/{notebook_name}.py"] = notebook_content


    # GitHub branch endpoints

    ref_url = f"{API_URL}/git/ref/heads/{GITHUB_BRANCH}"
    update_ref_url = f"{API_URL}/git/refs/heads/{GITHUB_BRANCH}"


    # Get latest branch commit

    ref_response = github_request("GET", ref_url)

    latest_commit_sha = ref_response.json()["object"]["sha"]

    commit_response = github_request(
        "GET",
        f"{API_URL}/git/commits/{latest_commit_sha}"
    )

    base_tree_sha = commit_response.json()["tree"]["sha"]


    # Read existing GitHub notebook files

    existing_files = {}

    for path in github_files:

        file_response = requests.get(
            f"{API_URL}/contents/{path}",
            headers=HEADERS,
            params={"ref": GITHUB_BRANCH},
            timeout=30
        )

        if file_response.status_code == 200:

            existing_files[path] = base64.b64decode(
                file_response.json()["content"].replace("\n", "")
            ).decode("utf-8")

        elif file_response.status_code != 404:

            file_response.raise_for_status()


    # Identify changed notebooks

    changed_files = {
        path: content
        for path, content in github_files.items()
        if existing_files.get(path) != content
    }

    if not changed_files:

        print("No changes detected. GitHub is already up to date.")

    else:

        print(f"Notebooks changed: {len(changed_files)}")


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
                "message": "Automated Databricks notebook update",
                "tree": new_tree_sha,
                "parents": [latest_commit_sha]
            }
        )

        new_commit_sha = new_commit_response.json()["sha"]


        # Check for concurrent branch updates

        latest_ref_response = github_request("GET", ref_url)

        current_sha = latest_ref_response.json()["object"]["sha"]

        if current_sha != latest_commit_sha:

            raise RuntimeError(
                "GitHub main branch changed during synchronization. "
                "No existing commit was overwritten. Rerun the job."
            )


        # Push commit to GitHub

        push_response = github_request(
            "PATCH",
            update_ref_url,
            json={
                "sha": new_commit_sha,
                "force": False
            }
        )

        print("Successfully committed and pushed notebooks to GitHub.")

        print("Updated notebooks:")

        for path in changed_files:
            print(path)


print("Databricks to GitHub synchronization completed.")
