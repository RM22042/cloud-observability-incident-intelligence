
import json
from sentence_transformers import SentenceTransformer
from sqlalchemy import text

from src.ingestion.db_connection import engine


MODEL_NAME = "all-MiniLM-L6-v2"


def main():

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded.")

    fetch_query = text("""
        SELECT
            incident_hour,
            enriched_summary,
            affected_datasets,
            total_predicted_anomalies,
            service_details
        FROM analytics.incident_enriched_summaries
        ORDER BY incident_hour
    """)

    insert_query = text("""
        INSERT INTO analytics.incident_enriched_embeddings (
            incident_hour,
            incident_summary,
            incident_metadata,
            embedding
        )
        VALUES (
            :incident_hour,
            :incident_summary,
            CAST(:incident_metadata AS JSONB),
            CAST(:embedding AS VECTOR)
        )
        ON CONFLICT (incident_hour)
        DO UPDATE SET
            incident_summary = EXCLUDED.incident_summary,
            incident_metadata = EXCLUDED.incident_metadata,
            embedding = EXCLUDED.embedding,
            created_at = CURRENT_TIMESTAMP
    """)

    with engine.begin() as connection:

        records = connection.execute(
            fetch_query
        ).mappings().all()

        print(f"Enriched summaries retrieved: {len(records)}")

        if not records:
            print("No summaries found.")
            return

        for index, record in enumerate(records, start=1):

            summary = record["enriched_summary"]

            embedding = model.encode(
                summary,
                normalize_embeddings=True
            )

            metadata = {
                "affected_datasets": record["affected_datasets"],
                "total_predicted_anomalies": float(
                    record["total_predicted_anomalies"]
                ),
                "service_details": record["service_details"]
            }

            connection.execute(
                insert_query,
                {
                    "incident_hour": record["incident_hour"],
                    "incident_summary": summary,
                    "incident_metadata": json.dumps(metadata),
                    "embedding": str(embedding.tolist())
                }
            )

            if index % 25 == 0:
                print(f"Embedded {index} incidents...")

    print("\nENRICHED EMBEDDING GENERATION COMPLETED")
    print(f"Total incidents embedded: {len(records)}")


if __name__ == "__main__":
    main()
