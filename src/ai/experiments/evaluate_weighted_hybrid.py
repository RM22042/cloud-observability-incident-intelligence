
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

    details = metadata.get("service_details", [])

    return {
        item["dataset"]
        for item in details
        if isinstance(item, dict) and item.get("dataset")
    }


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

    candidate_query = text("""
        SELECT
            incident_hour,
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

    if not candidates:
        print(f"No candidates found: {incident_hour}")
        return None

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

        jaccard = (
            len(intersection) / len(union)
            if union else 0.0
        )

        distance = float(candidate["distance"])

        vector_similarity = max(
            0.0,
            min(1.0, 1.0 - distance / 2.0)
        )

        combined_score = (
            DATASET_WEIGHT * jaccard
            + VECTOR_WEIGHT * vector_similarity
        )

        ranked_results.append({
            "incident_hour": candidate["incident_hour"],
            "jaccard": jaccard,
            "combined_score": combined_score,
            "exact_match": expected_services == retrieved_services
        })

    ranked_results.sort(
        key=lambda item: item["combined_score"],
        reverse=True
    )

    top_results = ranked_results[:TOP_K]

    relevant_count = sum(
        1 for item in top_results
        if item["jaccard"] > 0
    )

    mean_jaccard = sum(
        item["jaccard"] for item in top_results
    ) / len(top_results)

    exact_match_count = sum(
        1 for item in top_results
        if item["exact_match"]
    )

    reciprocal_rank = 0.0

    for rank, item in enumerate(top_results, start=1):

        if item["exact_match"]:
            reciprocal_rank = 1 / rank
            break

    print(f"\nReference: {incident_hour}")
    print(f"Candidate incidents: {len(candidates)}")

    for rank, item in enumerate(top_results, start=1):

        print(
            f"Rank {rank}: {item['incident_hour']} | "
            f"Jaccard: {item['jaccard']:.4f} | "
            f"Combined: {item['combined_score']:.4f}"
        )

    return {
        "hit_at_k": relevant_count / len(top_results),
        "mean_jaccard": mean_jaccard,
        "exact_match_rate": exact_match_count / len(top_results),
        "reciprocal_rank": reciprocal_rank
    }


def main():

    results = []

    with engine.connect() as connection:

        for incident_hour in REFERENCE_INCIDENTS:

            result = evaluate_incident(
                connection,
                incident_hour
            )

            if result:
                results.append(result)

    if not results:
        print("No evaluation results.")
        return

    count = len(results)

    avg_hit = sum(
        r["hit_at_k"] for r in results
    ) / count

    avg_jaccard = sum(
        r["mean_jaccard"] for r in results
    ) / count

    avg_exact = sum(
        r["exact_match_rate"] for r in results
    ) / count

    mrr = sum(
        r["reciprocal_rank"] for r in results
    ) / count

    print("\nWEIGHTED HYBRID EVALUATION")
    print("=" * 65)
    print(f"Reference incidents: {count}")
    print(f"Average Hit@5: {avg_hit:.4f}")
    print(f"Average Mean Jaccard@5: {avg_jaccard:.4f}")
    print(f"Average Exact Match Rate: {avg_exact:.4f}")
    print(f"Mean Reciprocal Rank: {mrr:.4f}")

    print("\nORIGINAL BASELINE")
    print("=" * 65)
    print("Average Hit@5: 1.0000")
    print("Average Mean Jaccard@5: 0.7333")
    print("Average Exact Match Rate: 0.6000")


if __name__ == "__main__":
    main()
