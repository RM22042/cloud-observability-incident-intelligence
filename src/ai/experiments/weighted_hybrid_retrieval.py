
import json

from sqlalchemy import text
from src.ingestion.db_connection import engine


REFERENCE_INCIDENTS = [
    "2018-04-28 04:00:00",
    "2018-04-30 04:00:00",
    "2018-06-17 09:00:00"
]

TOP_K = 5

DATASET_WEIGHT = 0.60
VECTOR_WEIGHT = 0.40


def extract_services(metadata):

    if isinstance(metadata, str):
        metadata = json.loads(metadata)

    if not isinstance(metadata, dict):
        return set()

    service_details = metadata.get("service_details", [])

    return {
        item["dataset"]
        for item in service_details
        if isinstance(item, dict) and item.get("dataset")
    }


def retrieve_weighted(connection, incident_hour):

    # Step 1: Fetch the reference incident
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
        return

    expected_services = extract_services(
        reference["incident_metadata"]
    )

    if not expected_services:
        print("No affected datasets found.")
        return

    print("\nReference incident:", incident_hour)
    print("Expected datasets:", sorted(expected_services))

    # Step 2: Retrieve all incidents sharing at least one dataset
    candidate_query = text("""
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
    """)

    candidates = connection.execute(
        candidate_query,
        {
            "query_vector": reference["embedding_text"],
            "incident_hour": incident_hour,
            "expected_services": list(expected_services)
        }
    ).mappings().all()

    print("Matching candidates:", len(candidates))

    if not candidates:
        print("No matching incidents found.")
        return

    # Step 3: Calculate the combined ranking score
    ranked_results = []

    for candidate in candidates:

        retrieved_services = extract_services(
            candidate["incident_metadata"]
        )

        intersection = expected_services.intersection(
            retrieved_services
        )

        union = expected_services.union(
            retrieved_services
        )

        jaccard_score = (
            len(intersection) / len(union)
            if union else 0.0
        )

        cosine_distance = float(candidate["distance"])

        # Convert cosine distance into a 0-to-1 similarity score
        vector_similarity = max(
            0.0,
            min(1.0, 1.0 - cosine_distance / 2.0)
        )

        combined_score = (
            DATASET_WEIGHT * jaccard_score
            + VECTOR_WEIGHT * vector_similarity
        )

        ranked_results.append({
            "incident_hour": candidate["incident_hour"],
            "datasets": retrieved_services,
            "jaccard": jaccard_score,
            "vector_similarity": vector_similarity,
            "combined_score": combined_score,
            "cosine_distance": cosine_distance
        })

    # Step 4: Sort by combined score
    ranked_results.sort(
        key=lambda item: item["combined_score"],
        reverse=True
    )

    # Step 5: Display the top five
    print("\nWEIGHTED HYBRID RESULTS")
    print("=" * 65)

    for rank, result in enumerate(
        ranked_results[:TOP_K], start=1
    ):

        print(f"\nRank: {rank}")
        print("Incident:", result["incident_hour"])
        print("Datasets:", sorted(result["datasets"]))
        print(f"Jaccard score: {result['jaccard']:.4f}")
        print(
            f"Vector similarity: "
            f"{result['vector_similarity']:.4f}"
        )
        print(
            f"Combined score: "
            f"{result['combined_score']:.4f}"
        )
        print(
            f"Cosine distance: "
            f"{result['cosine_distance']:.6f}"
        )


def main():

    with engine.connect() as connection:

        for incident_hour in REFERENCE_INCIDENTS:

            retrieve_weighted(
                connection,
                incident_hour
            )


if __name__ == "__main__":
    main()
