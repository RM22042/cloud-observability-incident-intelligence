
import pandas as pd
from sqlalchemy import text
from sklearn.ensemble import IsolationForest

from db_connection import engine


CONTAMINATION_VALUES = [0.01, 0.02, 0.05]


def create_features(group):
    group = group.sort_values(
        ["timestamp", "observation_id"]
    ).copy()

    previous_values = group["value"].shift(1)

    features = pd.DataFrame(index=group.index)

    features["value"] = group["value"]

    # Historical rolling statistics (previous observations only)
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

    features = features.fillna(0)

    return group, features


def evaluate_model(tp, fp, fn, tn):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    accuracy = (
        (tp + tn) / (tp + fp + fn + tn)
    )

    return precision, recall, f1, accuracy


def run_tuning():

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

    results = []

    # Test each contamination setting
    for contamination in CONTAMINATION_VALUES:

        print(f"\nTesting contamination: {contamination}")

        tp = fp = fn = tn = 0
        predicted_anomalies = 0
        files_processed = 0

        for (dataset, source_file), group in df.groupby(
            ["dataset", "source_file"]
        ):

            if len(group) < 10:
                continue

            group, features = create_features(group)

            model = IsolationForest(
                n_estimators=200,
                contamination=contamination,
                random_state=42,
                n_jobs=-1
            )

            predictions = model.fit_predict(features)

            # -1 = anomaly, 1 = normal
            predicted = (predictions == -1).astype(int)
            actual = group["label"].to_numpy()

            tp += int(((actual == 1) & (predicted == 1)).sum())
            fp += int(((actual == 0) & (predicted == 1)).sum())
            fn += int(((actual == 1) & (predicted == 0)).sum())
            tn += int(((actual == 0) & (predicted == 0)).sum())

            predicted_anomalies += int(predicted.sum())
            files_processed += 1

        precision, recall, f1, accuracy = evaluate_model(
            tp, fp, fn, tn
        )

        results.append({
            "contamination": contamination,
            "files_processed": files_processed,
            "predicted_anomalies": predicted_anomalies,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(accuracy, 4)
        })

        print("Predicted anomalies:", predicted_anomalies)
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1-score:", round(f1, 4))
        print("Accuracy:", round(accuracy, 4))

    results_df = pd.DataFrame(results)

    # Save experiment results in PostgreSQL
    results_df.to_sql(
        name="ml_tuning_results",
        schema="analytics",
        con=engine,
        if_exists="replace",
        index=False
    )

    print("\n========== TUNING SUMMARY ==========")
    print(results_df.to_string(index=False))

    best_result = results_df.loc[
        results_df["f1_score"].idxmax()
    ]

    print("\nBest contamination:", best_result["contamination"])
    print("Best F1-score:", best_result["f1_score"])

    print("\nResults saved to analytics.ml_tuning_results")


if __name__ == "__main__":
    run_tuning()
