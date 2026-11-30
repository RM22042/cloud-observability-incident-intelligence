
import json
from sentence_transformers import SentenceTransformer
from sqlalchemy import text

from src.ingestion.db_connection import engine


def generate_incident_embeddings():

    print("\nLoading embedding model...")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Embedding model loaded successfully!")

    # Retrieve historical incident records
    query = text("""
        SELECT
            incident_hour,
            affected_datasets,
            total_predicted_anomalies,
            affected_services,
            service_details
        FROM analytics.ai_incident_context
        ORDER BY incident_hour
    """)

    with engine.connect() as connection:
        incidents = connection.execute(query).mappings().all()

    print(f"\nIncident records retrieved: {len(incidents)}")

    if not incidents:
        print("No incident records found.")
        return

    insert_query = text("""
        INSERT INTO analytics.incident_embeddings
        (
            incident_hour,
            incident_summary,
            incident_metadata,
            embedding
        )
        VALUES
        (
            :incident_hour,
            :incident_summary,
            CAST(:incident_metadata AS JSONB),
            CAST(:embedding AS VECTOR)
        )
    """)

    inserted_count = 0

    with engine.begin() as connection:

        for incident in incidents:

            # Convert incident details into readable text
            summary = f"""
            Incident occurred at {incident['incident_hour']}.
            Affected datasets: {incident['affected_datasets']}.
            Total predicted anomalies: {incident['total_predicted_anomalies']}.
            Affected services: {incident['affected_services']}.
            Service details: {json.dumps(incident['service_details'], default=str)}.
            """

            # Generate 384-dimensional embedding
            vector = model.encode(
                summary,
                normalize_embeddings=True
            )

            # Convert vector into PostgreSQL-compatible text
            vector_string = "[" + ",".join(
                str(float(value)) for value in vector
            ) + "]"

            metadata = {
                "affected_datasets": incident["affected_datasets"],
                "total_predicted_anomalies": int(
                    incident["total_predicted_anomalies"]
                ),
                "affected_services": incident["affected_services"],
                "service_details": incident["service_details"]
            }

            connection.execute(
                insert_query,
                {
                    "incident_hour": incident["incident_hour"],
                    "incident_summary": summary.strip(),
                    "incident_metadata": json.dumps(metadata, default=str),
                    "embedding": vector_string
                }
            )

            inserted_count += 1

            print(
                f"Embedded incident {inserted_count}: "
                f"{incident['incident_hour']}"
            )

    print("\n========== EMBEDDING GENERATION COMPLETED ==========")
    print(f"Total incidents embedded: {inserted_count}")


if __name__ == "__main__":
    generate_incident_embeddings()

