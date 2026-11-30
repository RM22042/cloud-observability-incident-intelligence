
import pandas as pd
from sqlalchemy import text
from sklearn.ensemble import IsolationForest

from db_connection import engine


def detect_anomalies():

    print("Reading telemetry data from PostgreSQL...")

    with engine.connect() as connection:
        df = pd.read_sql_query(
            text("""
                SELECT
                    observation_id,
                    dataset,
                    source_file,
                    timestamp,
                    value,
                    label
                FROM staging.telemetry_observations
                WHERE value IS NOT NULL
                  AND timestamp IS NOT NULL
            """),
            connection
        )

    print("Records retrieved:", len(df))

    predictions = []

    # Train a separate model for each telemetry file
    for (dataset, source_file), group in df.groupby(
        ["dataset", "source_file"]
    ):

        group = group.sort_values("timestamp").copy()

        if len(group) < 10:
            continue

        # Feature engineering
        features = pd.DataFrame(index=group.index)

        features["value"] = group["value"]

        features["rolling_mean"] = (
            group["value"].rolling(
                window=5, min_periods=1
            ).mean()
        )

        features["rolling_std"] = (
            group["value"].rolling(
                window=5, min_periods=2
            ).std().fillna(0)
        )

        features["absolute_change"] = (
            group["value"].diff().abs().fillna(0)
        )

        # Train Isolation Forest
        model = IsolationForest(
            n_estimators=200,
            contamination="auto",
            random_state=42
        )

        model_predictions = model.fit_predict(features)

        # -1 means anomaly; 1 means normal
        result = group[
            [
                "observation_id",
                "dataset",
                "source_file",
                "timestamp",
                "value",
                "label"
            ]
        ].copy()

        result["ml_anomaly"] = (
            model_predictions == -1
        ).astype(int)

        # Higher score means more anomalous
        result["anomaly_score"] = (
            -model.decision_function(features)
        )

        predictions.append(result)

    if not predictions:
        raise RuntimeError("No predictions were generated.")

    final_df = pd.concat(predictions, ignore_index=True)

    # Store ML predictions in PostgreSQL
    final_df.to_sql(
        name="ml_anomaly_predictions",
        schema="analytics",
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=10000
    )

    print("\n========== ML SUMMARY ==========")
    print("Files processed:", len(predictions))
    print("Records analyzed:", len(final_df))
    print(
        "ML anomalies detected:",
        int(final_df["ml_anomaly"].sum())
    )
    print("Table: analytics.ml_anomaly_predictions")
    print("ANOMALY DETECTION COMPLETED")


if __name__ == "__main__":
    detect_anomalies()
