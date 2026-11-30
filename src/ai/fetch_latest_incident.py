
import json

from sqlalchemy import text

from src.ingestion.db_connection import engine


def fetch_latest_incident():

    query = text("""
        SELECT
            incident_hour,
            affected_datasets,
            total_predicted_anomalies,
            affected_services,
            service_details

        FROM analytics.ai_incident_context

        ORDER BY incident_hour DESC

        LIMIT 1
    """)

    with engine.connect() as connection:

        incident = connection.execute(
            query
        ).mappings().first()

    if incident is None:
        print("No incident context found.")
        return None

    # Convert service details into a Python object
    service_details = incident["service_details"]

    if isinstance(service_details, str):
        service_details = json.loads(service_details)

    # Extract actual dataset names from database records
    affected_datasets = [
        item["dataset"]
        for item in service_details
        if isinstance(item, dict) and item.get("dataset")
    ]

    incident_context = {
        "incident_hour": incident["incident_hour"],
        "affected_datasets": affected_datasets,
        "total_predicted_anomalies": int(
            incident["total_predicted_anomalies"]
        ),
        "affected_services": incident["affected_services"],
        "service_details": service_details
    }

    return incident_context


def main():

    incident = fetch_latest_incident()

    if incident is None:
        return

    print("\nLATEST INCIDENT CONTEXT")
    print("=" * 60)

    print("Incident hour:", incident["incident_hour"])

    print("Affected datasets:", incident["affected_datasets"])

    print(
        "Total predicted anomalies:",
        incident["total_predicted_anomalies"]
    )

    print("Affected services:", incident["affected_services"])

    print("\nSERVICE DETAILS")

    print(
        json.dumps(
            incident["service_details"],
            indent=4,
            default=str
        )
    )


if __name__ == "__main__":
    main()
