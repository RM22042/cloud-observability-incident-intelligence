
import json

from sqlalchemy import text
from src.ingestion.db_connection import engine


# Known incident selected from our incident context table
REFERENCE_INCIDENT = "2018-06-17 09:00:00"
TOP_K = 5


def extract_services(metadata):
    """Extract affected dataset names from incident metadata."""

    if isinstance(metadata, str):
        metadata = json.loads(metadata)

    if not isinstance(metadata, dict):
        return set()

    services = metadata.get("affected_services", [])

    if isinstance(services, str):
        services = [
            service.strip()
            for service in services.split(",")
            if service.strip()
        ]

    if isinstance(services, list) and services:
        return set(services)

    # Fallback: use the keys in service_details
    details = metadata.get("service_details", {})

    if isinstance(details, dict):
        return set(details.keys())

    return set()


def evaluate_retrieval():

    with engine.connect() as connection:

        # 1. Fetch the reference incident and its stored embedding
        reference_query = text("""
            SELECT
                incident_hour,
                incident_summary,
                incident_metadata,
                embedding::text AS embedding_text
            FROM analytics.incident_embeddings
            WHERE incident_hour = :incident_hour
            LIMIT 1
        """)

        reference = connection.execute(
            reference_query,
            {"incident_hour": REFERENCE_INCIDENT}
        ).mappings().first()

        if reference is None:
            print("Reference incident not found.")
            return

        expected_services = extract_services(
            reference["incident_metadata"]
        )

        print("\nRAG RETRIEVAL EVALUATION")
        print("=" * 55)
        print("Reference incident:", reference["incident_hour"])
        print("Expected datasets:", sorted(expected_services))

        # 2. Retrieve the five nearest incidents,
        # excluding the reference incident itself
        retrieval_query = text("""
            SELECT
                incident_hour,
                incident_summary,
                incident_metadata,
                embedding <=> CAST(:query_vector AS VECTOR) AS distance
            FROM analytics.incident_embeddings
            WHERE incident_hour <> :incident_hour
            ORDER BY embedding <=> CAST(:query_vector AS VECTOR)
            LIMIT :top_k
        """)

        results = connection.execute(
            retrieval_query,
            {
                "query_vector": reference["embedding_text"],
                "incident_hour": REFERENCE_INCIDENT,
                "top_k": TOP_K
            }
        ).mappings().all()

    if not results:
        print("No similar incidents retrieved.")
        return

    # 3. Compare affected datasets
    jaccard_scores = []
    relevant_count = 0

    print("\nRETRIEVED INCIDENTS")
    print("-" * 55)

    for rank, result in enumerate(results, start=1):

        retrieved_services = extract_services(
            result["incident_metadata"]
        )

        common_services = expected_services.intersection(
            retrieved_services
        )

        all_services = expected_services.union(
            retrieved_services
        )

        if all_services:
            jaccard = len(common_services) / len(all_services)
        else:
            jaccard = 0.0

        if common_services:
            relevant_count += 1

        jaccard_scores.append(jaccard)

        print(f"\nRank: {rank}")
        print("Incident:", result["incident_hour"])
        print("Retrieved datasets:", sorted(retrieved_services))
        print("Common datasets:", sorted(common_services))
        print(f"Jaccard overlap: {jaccard:.4f}")
        print(f"Cosine distance: {float(result['distance']):.6f}")

    # 4. Calculate proxy evaluation metrics
    hit_at_k = relevant_count / len(results)
    mean_jaccard = sum(jaccard_scores) / len(jaccard_scores)

    print("\nEVALUATION SUMMARY")
    print("=" * 55)
    print(f"Retrieved incidents: {len(results)}")
    print(f"Incidents sharing at least one dataset: {relevant_count}")
    print(f"Hit@{len(results)}: {hit_at_k:.4f}")
    print(f"Mean Jaccard@{len(results)}: {mean_jaccard:.4f}")

    print("\nNote: These are dataset-overlap proxy metrics,")
    print("not ground-truth semantic relevance measurements.")


if __name__ == "__main__":
    evaluate_retrieval()
