
from pathlib import Path
import pandas as pd
from sqlalchemy import text
from ingestion.db_connection import engine

# 1. Define project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed"
)

# 2. Load all processed CSV files into PostgreSQL
def load_csv_files():

    csv_files = sorted(PROCESSED_DATA_PATH.rglob("*.csv"))
    print("Project root:", PROJECT_ROOT)
    print("Processed data folder:", PROCESSED_DATA_PATH)
    print("Folder exists:", PROCESSED_DATA_PATH.exists())

    print(f"Discovered {len(csv_files)} processed CSV files")

    total_rows = 0

    # One transaction for the complete load
    with engine.begin() as connection:

        # Clear previous data so rerunning this script
        # does not create duplicate records
        connection.execute(
            text("""
                TRUNCATE TABLE
                staging.telemetry_observations
                RESTART IDENTITY;
            """)
        )

        for file in csv_files:

            # Read CSV
            df = pd.read_csv(file)

            # Convert timestamp into datetime
            df["TimeStamp"] = pd.to_datetime(
                df["TimeStamp"],
                errors="coerce"
            )

            # Rename columns to match PostgreSQL
            df = df.rename(columns={
                "TimeStamp": "timestamp",
                "Value": "value",
                "Label": "label"
            })

            # Preserve source information
            df["dataset"] = file.parent.name
            df["source_file"] = file.name

            # Load into PostgreSQL
            df.to_sql(
                name="telemetry_observations",
                schema="staging",
                con=connection,
                if_exists="append",
                index=False,
                chunksize=10000
            )

            total_rows += len(df)

            print(f"Loaded: {file.name} | Rows: {len(df)}")

    print("\n========== LOAD SUMMARY ==========")
    print("Files loaded:", len(csv_files))
    print("Total rows loaded:", total_rows)
    print("Target: staging.telemetry_observations")
    print("DATABASE LOAD COMPLETED")


if __name__ == "__main__":
    load_csv_files()
