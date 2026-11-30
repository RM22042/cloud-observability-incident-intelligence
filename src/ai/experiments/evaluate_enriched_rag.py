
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

    if not isinstance(metadata, dict):
        return set()

    services = metadata.get("affected_services", [])

    if isinstance(services, str):
        return {
            service.strip()
            for service in services.split(",")
            if service.strip()
        }

    if isinstance(services, list):
        return set(services)

    return set()


def extract_enriched_services(metadata):

    if isinstance(metadata, str):
        metadata = json.loads(metadata)

    if not isinstance(metadata, dict):
        return set()

    service_details = metadata.get("service_details", [])

    if isinstance(service_details, list):
        return {
            item["dataset"]
            for item in service_details
            if isinstance(item, dict) and item.get("dataset")
        }

    if isinstance(service_details, dict):
        return set(service_details.keys())

    return set()

def evaluate_incident(connection, incident_hour):

    reference_query = text("""
        SELECT
            incident_hour,
            incident_metadata,
            embedding::text AS embedding_text
        FROM analytics.incident_enriched_embeddings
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

    reference_metadata = reference["incident_metadata"]

    if isinstance(reference_metadata, str):
        reference_metadata = json.loads(reference_metadata)

    expected_services = extract_enriched_services(
      reference_metadata
)

    if not expected_services:
        print(f"No reference services found: {incident_hour}")
        return None

    retrieval_query = text("""
        SELECT
            incident_hour,
            incident_metadata,
            embedding <=> CAST(:query_vector AS VECTOR) AS distance
        FROM analytics.incident_enriched_embeddings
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
        return None

    jaccard_scores = []
    relevant_count = 0
    exact_matches = 0

    for result in results:

        metadata = result["incident_metadata"]

        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        retrieved_services = extract_enriched_services(
           metadata
        )

        common = expected_services.intersection(
            retrieved_services
        )

        union = expected_services.union(
            retrieved_services
        )

        jaccard = len(common) / len(union) if union else 0.0

        jaccard_scores.append(jaccard)

        if common:
            relevant_count += 1

        if expected_services == retrieved_services:
            exact_matches += 1

        print(
            f"  Retrieved: {result['incident_hour']} | "
            f"Jaccard: {jaccard:.4f} | "
            f"Distance: {float(result['distance']):.6f}"
        )

    return {
        "incident_hour": incident_hour,
        "hit_at_k": relevant_count / len(results),
        "mean_jaccard": sum(jaccard_scores) / len(jaccard_scores),
        "exact_match_rate": exact_matches / len(results)
    }


def main():

    all_results = []

    with engine.connect() as connection:

        for incident_hour in REFERENCE_INCIDENTS:

            print(f"\nReference incident: {incident_hour}")

            result = evaluate_incident(
                connection,
                incident_hour
            )

            if result:
                all_results.append(result)

    if not all_results:
        print("\nNo evaluation results available.")
        return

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

    print("\nENRICHED RAG EVALUATION")
    print("=" * 65)
    print(f"Reference incidents evaluated: {count}")
    print(f"Average Hit@5: {avg_hit:.4f}")
    print(f"Average Mean Jaccard@5: {avg_jaccard:.4f}")
    print(f"Average Exact Match Rate: {avg_exact:.4f}")

    print("\nORIGINAL BASELINE")
    print("=" * 65)
    print("Average Hit@5: 1.0000")
    print("Average Mean Jaccard@5: 0.7333")
    print("Average Exact Match Rate: 0.6000")

    print("\nNote: These metrics measure dataset overlap,")
    print("not ground-truth semantic relevance or root-cause accuracy.")


if __name__ == "__main__":
    main()
