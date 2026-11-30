
import json
from sqlalchemy import text

from src.ingestion.db_connection import engine


# Three reference incidents used in our individual tests
REFERENCE_INCIDENTS = [
    "2018-04-28 04:00:00",
    "2018-04-30 04:00:00",
    "2018-06-17 09:00:00"
]

TOP_K = 5


def extract_services(metadata):

    if isinstance(metadata, str):
        metadata = json.loads(metadata)

    if not isinstance(metadata, dict):
        return set()

    services = metadata.get("affected_services", [])

    if isinstance(services, str):
        return {
            service.strip()
            for service in services.split(",")
            if service.strip()
        }

    if isinstance(services, list) and services:
        return set(services)

    details = metadata.get("service_details", {})

    if isinstance(details, dict):
        return set(details.keys())

    return set()


def evaluate_incident(connection, incident_hour):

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

    expected_services = extract_services(
        reference["incident_metadata"]
    )

    retrieval_query = text("""
        SELECT
            incident_hour,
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
            "incident_hour": incident_hour,
            "top_k": TOP_K
        }
    ).mappings().all()

    if not results:
        print(f"No results retrieved for: {incident_hour}")
        return None

    jaccard_scores = []
    relevant_count = 0
    exact_matches = 0

    for result in results:

        retrieved_services = extract_services(
            result["incident_metadata"]
        )

        common = expected_services.intersection(
            retrieved_services
        )

        union = expected_services.union(retrieved_services)

        jaccard = len(common) / len(union) if union else 0.0

        jaccard_scores.append(jaccard)

        if common:
            relevant_count += 1

        if expected_services == retrieved_services:
            exact_matches += 1

    return {
        "incident_hour": incident_hour,
        "hit_at_k": relevant_count / len(results),
        "mean_jaccard": sum(jaccard_scores) / len(jaccard_scores),
        "exact_match_rate": exact_matches / len(results),
        "retrieved_count": len(results)
    }


def main():

    all_results = []

    with engine.connect() as connection:

        for incident_hour in REFERENCE_INCIDENTS:

            result = evaluate_incident(
                connection,
                incident_hour
            )

            if result:
                all_results.append(result)

    if not all_results:
        print("No evaluation results available.")
        return

    print("\nBATCH RAG EVALUATION")
    print("=" * 70)

    for result in all_results:

        print(f"\nReference: {result['incident_hour']}")
        print(f"Hit@5: {result['hit_at_k']:.4f}")
        print(f"Mean Jaccard@5: {result['mean_jaccard']:.4f}")
        print(f"Exact match rate: {result['exact_match_rate']:.4f}")

    count = len(all_results)

    avg_hit = sum(
        r["hit_at_k"] for r in all_results
    ) / count

    avg_jaccard = sum(
        r["mean_jaccard"] for r in all_results
    ) / count

    avg_exact = sum(
        r["exact_match_rate"] for r in all_results
    ) / count

    print("\nOVERALL BASELINE")
    print("=" * 70)
    print(f"Reference incidents evaluated: {count}")
    print(f"Average Hit@5: {avg_hit:.4f}")
    print(f"Average Mean Jaccard@5: {avg_jaccard:.4f}")
    print(f"Average Exact Match Rate: {avg_exact:.4f}")


if __name__ == "__main__":
    main()
