
import json

from sqlalchemy import text
from src.ingestion.db_connection import engine


REFERENCE_INCIDENTS = [
    "2018-04-28 04:00:00",
    "2018-04-30 04:00:00",
    "2018-06-17 09:00:00"
]

TOP_K = 5


def extract_services(metadata):

    if isinstance(metadata, str):
        metadata = json.loads(metadata)

    service_details = metadata.get("service_details", [])

    return {
        item["dataset"]
        for item in service_details
        if isinstance(item, dict) and item.get("dataset")
    }


def retrieve_hybrid(connection, incident_hour):

    # Fetch the reference incident
    reference_query = text("""
        SELECT
            incident_hour,
            incident_metadata,
            embedding::text AS embedding_text
        FROM analytics.incident_embeddings
        WHERE incident_hour = :incident_hour
        LIMIT 1
    """)

    reference = connection.execute(
        reference_query,
        {"incident_hour": incident_hour}
    ).mappings().first()

    if reference is None:
        print(f"Reference not found: {incident_hour}")
        return None

    metadata = reference["incident_metadata"]

    if isinstance(metadata, str):
        metadata = json.loads(metadata)

    expected_services = extract_services(metadata)

    print("\nReference incident:", incident_hour)
    print("Reference datasets:", sorted(expected_services))

    if not expected_services:
        print("No affected datasets found.")
        return None

    # Filter by overlapping datasets, then rank by vector similarity
    retrieval_query = text("""
        SELECT
            incident_hour,
            incident_summary,
            incident_metadata,
            embedding <=> CAST(:query_vector AS VECTOR) AS distance
        FROM analytics.incident_embeddings
        WHERE incident_hour <> :incident_hour

        AND EXISTS (
            SELECT 1
            FROM jsonb_array_elements(
                incident_metadata->'service_details'
            ) AS service
            WHERE service->>'dataset' = ANY(
                CAST(:expected_services AS TEXT[])
            )
        )

        ORDER BY embedding <=> CAST(:query_vector AS VECTOR)
        LIMIT :top_k
    """)

    results = connection.execute(
        retrieval_query,
        {
            "query_vector": reference["embedding_text"],
            "incident_hour": incident_hour,
            "expected_services": list(expected_services),
            "top_k": TOP_K
        }
    ).mappings().all()

    if not results:
        print("No matching historical incidents found.")
        return []

    print("\nHYBRID RETRIEVAL RESULTS")
    print("-" * 60)

    for rank, result in enumerate(results, start=1):

        retrieved_metadata = result["incident_metadata"]

        if isinstance(retrieved_metadata, str):
            retrieved_metadata = json.loads(retrieved_metadata)

        retrieved_services = extract_services(
            retrieved_metadata
        )

        common = expected_services.intersection(
            retrieved_services
        )

        print(f"\nRank: {rank}")
        print("Incident:", result["incident_hour"])
        print("Retrieved datasets:", sorted(retrieved_services))
        print("Common datasets:", sorted(common))
        print(f"Cosine distance: {float(result['distance']):.6f}")

    return results


def main():

    with engine.connect() as connection:

        for incident_hour in REFERENCE_INCIDENTS:

            retrieve_hybrid(
                connection,
                incident_hour
            )


if __name__ == "__main__":
    main()
