
import csv
import json
from pathlib import Path

# 1. Locate project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "microsoft-cloud-monitoring-dataset"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "validation_reports"
    / "dataset_inventory.csv"
)

# 2. Discover dataset files
dataset_folders = [
    folder for folder in DATASET_PATH.iterdir()
    if folder.is_dir()
]

csv_files = sorted(DATASET_PATH.rglob("*.csv"))

# 3. Prepare inventory records
inventory = []

for csv_file in csv_files:

    # Find corresponding metadata file
    metadata_file = csv_file.with_name(
        csv_file.name + "-metadata.json"
    )

    # Read CSV column names
    with open(csv_file, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        columns = next(reader, [])

    # Read JSON metadata
    metadata = {}

    if metadata_file.exists():
        with open(metadata_file, "r", encoding="utf-8") as file:
            metadata = json.load(file)

    # Extract metadata information
    publisher_info = metadata.get("schema:publisher", {})

    inventory.append({
        "dataset": csv_file.parent.name,
        "csv_file": csv_file.name,
        "metadata_file": metadata_file.name if metadata_file.exists() else "",
        "metadata_status": "Found" if metadata_file.exists() else "Missing",
        "csv_size_bytes": csv_file.stat().st_size,
        "columns": ", ".join(columns),
        "publisher": publisher_info.get("schema:name", ""),
        "notes": " | ".join(metadata.get("notes", []))
    })

# 4. Create report directory if necessary
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

# 5. Write inventory into CSV
fieldnames = [
    "dataset",
    "csv_file",
    "metadata_file",
    "metadata_status",
    "csv_size_bytes",
    "columns",
    "publisher",
    "notes"
]

with open(REPORT_PATH, "w", encoding="utf-8-sig", newline="") as file:

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(inventory)

# 6. Display results
print("=" * 55)
print("DATASET INVENTORY REPORT")
print("=" * 55)

print(f"Dataset folders: {len(dataset_folders)}")
print(f"CSV files discovered: {len(csv_files)}")
print(f"Inventory records created: {len(inventory)}")

matched = sum(
    1 for item in inventory
    if item["metadata_status"] == "Found"
)

print(f"Metadata files matched: {matched}")
print(f"Metadata files missing: {len(inventory) - matched}")

print(f"\nReport saved at:\n{REPORT_PATH}")

print("\nINVENTORY GENERATION COMPLETED")
