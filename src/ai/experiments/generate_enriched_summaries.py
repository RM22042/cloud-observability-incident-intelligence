
import json

from sqlalchemy import text
from src.ingestion.db_connection import engine


def format_number(value):
    """Format numeric telemetry values for readable summaries."""

    if value is None:
        return "not available"

    return f"{float(value):,.4f}".rstrip("0").rstrip(".")


def build_enriched_summary(record):

    incident_hour = record["incident_hour"]
    affected_datasets = record["affected_datasets"]
    total_anomalies = record["total_predicted_anomalies"]
    service_details = record["service_details"]

    if isinstance(service_details, str):
        service_details = json.loads(service_details)

    if isinstance(service_details, dict):
        service_details = [
            {"dataset": name, **details}
            for name, details in service_details.items()
        ]

    if not isinstance(service_details, list):
        service_details = []

    lines = [
        f"Incident time: {incident_hour}.",
        f"Number of affected datasets: {affected_datasets}.",
        f"Total predicted anomalies: {format_number(total_anomalies)}.",
        "Dataset-level telemetry observations:"
    ]

    for service in service_details:

        dataset = service.get("dataset", "Unknown dataset")
        anomalies = service.get("anomalies", "not available")
        peak = service.get("peak_value")
        average = service.get("average_value")
        score = service.get("highest_anomaly_score")

        lines.append(
            f"{dataset}: {anomalies} predicted anomalies; "
            f"peak value {format_number(peak)}; "
            f"average value {format_number(average)}; "
            f"highest anomaly score {format_number(score)}."
        )

    lines.append(
        "These datasets showed predicted anomalies during the same hour. "
        "This temporal overlap does not establish causation."
    )

    return "\n".join(lines)


def main():

    print("Fetching incident context records...")

    fetch_query = text("""
        SELECT
            incident_hour,
            affected_datasets,
            total_predicted_anomalies,
            service_details
        FROM analytics.ai_incident_context
        ORDER BY incident_hour
    """)

    create_table_query = text("""
        CREATE TABLE IF NOT EXISTS analytics.incident_enriched_summaries (
            incident_hour TIMESTAMP PRIMARY KEY,
            enriched_summary TEXT NOT NULL,
            affected_datasets BIGINT,
            total_predicted_anomalies NUMERIC,
            service_details JSONB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    insert_query = text("""
        INSERT INTO analytics.incident_enriched_summaries (
            incident_hour,
            enriched_summary,
            affected_datasets,
            total_predicted_anomalies,
            service_details
        )
        VALUES (
            :incident_hour,
            :enriched_summary,
            :affected_datasets,
            :total_predicted_anomalies,
            CAST(:service_details AS JSONB)
        )
        ON CONFLICT (incident_hour)
        DO UPDATE SET
            enriched_summary = EXCLUDED.enriched_summary,
            affected_datasets = EXCLUDED.affected_datasets,
            total_predicted_anomalies = EXCLUDED.total_predicted_anomalies,
            service_details = EXCLUDED.service_details,
            created_at = CURRENT_TIMESTAMP
    """)

    with engine.begin() as connection:

        records = connection.execute(
            fetch_query
        ).mappings().all()

        print(f"Incident records retrieved: {len(records)}")

        if not records:
            print("No incident records found.")
            return

        connection.execute(create_table_query)

        for index, record in enumerate(records, start=1):

            summary = build_enriched_summary(record)

            connection.execute(
                insert_query,
                {
                    "incident_hour": record["incident_hour"],
                    "enriched_summary": summary,
                    "affected_datasets": record["affected_datasets"],
                    "total_predicted_anomalies": record[
                        "total_predicted_anomalies"
                    ],
                    "service_details": json.dumps(
                        record["service_details"]
                    )
                }
            )

            if index <= 3:
                print(f"\nSummary preview {index}:")
                print(summary)
                print("-" * 60)

        print("\nENRICHED SUMMARY GENERATION COMPLETED")
        print(f"Records processed: {len(records)}")
        print("Target: analytics.incident_enriched_summaries")


if __name__ == "__main__":
    main()
