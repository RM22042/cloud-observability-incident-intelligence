
import pandas as pd
from sqlalchemy import text
from sklearn.ensemble import IsolationForest

from db_connection import engine

BEST_CONTAMINATION = 0.02


def create_features(group):

    group = group.sort_values(
        ["timestamp", "observation_id"]
    ).copy()

    previous_values = group["value"].shift(1)

    features = pd.DataFrame(index=group.index)

    features["value"] = group["value"]

    features["previous_mean"] = (
        previous_values.rolling(
            window=5, min_periods=1
        ).mean()
    )

    features["previous_std"] = (
        previous_values.rolling(
            window=5, min_periods=2
        ).std()
    )

    features["absolute_change"] = (
        group["value"].diff().abs()
    )

    return group, features.fillna(0)


def run_pipeline():

    print("Reading telemetry from PostgreSQL...")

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

    predictions = []

    print("Records retrieved:", len(df))

    for (dataset, source_file), group in df.groupby(
        ["dataset", "source_file"]
    ):

        if len(group) < 10:
            continue

        group, features = create_features(group)

        model = IsolationForest(
            n_estimators=200,
            contamination=BEST_CONTAMINATION,
            random_state=42,
            n_jobs=-1
        )

        model_predictions = model.fit_predict(features)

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

        result["anomaly_score"] = (
            -model.decision_function(features)
        )

        result["model_name"] = "Isolation Forest V1"

        predictions.append(result)

    if not predictions:
        raise RuntimeError("No predictions generated.")

    final_df = pd.concat(
        predictions,
        ignore_index=True
    )

    final_df.to_sql(
        name="final_ml_predictions",
        schema="analytics",
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=10000
    )

    print("\n========== FINAL ML SUMMARY ==========")
    print("Files processed:", len(predictions))
    print("Records analyzed:", len(final_df))
    print(
        "Predicted anomalies:",
        int(final_df["ml_anomaly"].sum())
    )
    print("Contamination:", BEST_CONTAMINATION)
    print("Target: analytics.final_ml_predictions")
    print("FINAL ML PIPELINE COMPLETED")


if __name__ == "__main__":
    run_pipeline()
