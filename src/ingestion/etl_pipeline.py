
from pathlib import Path
import pandas as pd


# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = (
    PROJECT_ROOT / "data" / "raw"
    / "microsoft-cloud-monitoring-dataset"
)

PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
)


# 2. EXTRACT
def extract_data():

    csv_files = list(RAW_DATA_PATH.rglob("*.csv"))

    print(f"Discovered {len(csv_files)} CSV files")

    return csv_files


# 3. TRANSFORM
def transform_data(df):

    df = df.copy()

    # Convert timestamp into datetime
    df["TimeStamp"] = pd.to_datetime(
        df["TimeStamp"],
        errors="coerce"
    )

    # Remove exact duplicate records
    duplicates_removed = df.duplicated().sum()

    df = df.drop_duplicates()

    return df, duplicates_removed


# 4. LOAD
def load_data(df, file):

    output_folder = PROCESSED_DATA_PATH / file.parent.name

    output_folder.mkdir(parents=True, exist_ok=True)

    output_file = output_folder / file.name

    df.to_csv(output_file, index=False)

    return output_file


# 5. RUN COMPLETE ETL PIPELINE
def run_etl():

    csv_files = extract_data()

    total_rows = 0
    total_duplicates = 0

    for file in csv_files:

        # Extract
        df = pd.read_csv(file)

        # Transform
        df, duplicates_removed = transform_data(df)

        # Load
        load_data(df, file)

        total_rows += len(df)
        total_duplicates += duplicates_removed

    print("\n========== ETL SUMMARY ==========")
    print("Files processed:", len(csv_files))
    print("Rows after transformation:", total_rows)
    print("Duplicate rows removed:", total_duplicates)
    print("Output directory:", PROCESSED_DATA_PATH)
    print("ETL PIPELINE COMPLETED")


if __name__ == "__main__":
    run_etl()
