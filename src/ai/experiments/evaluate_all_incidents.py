
import json

from sqlalchemy import text
from src.ingestion.db_connection import engine


TOP_K = 5
DATASET_WEIGHT = 0.60
VECTOR_WEIGHT = 0.40


def extract_services(metadata):

    if isinstance(metadata, str):
        metadata = json.loads(metadata)

    if not isinstance(metadata, dict):
        return set()

    details = metadata.get("service_details", [])

    if not isinstance(details, list):
        return set()

    return {
        item["dataset"]
        for item in details
        if isinstance(item, dict) and item.get("dataset")
    }


def calculate_metrics(ranked_results):

    top_results = ranked_results[:TOP_K]

    if not top_results:
        return None

    hit_count = sum(
        1 for item in top_results
        if item["jaccard"] > 0
    )

    mean_jaccard = sum(
        item["jaccard"] for item in top_results
    ) / len(top_results)

    exact_count = sum(
        1 for item in top_results
        if item["exact_match"]
    )

    reciprocal_rank = 0.0

    for rank, item in enumerate(top_results, start=1):

        if item["exact_match"]:
            reciprocal_rank = 1 / rank
            break

    return {
        "hit_at_5": hit_count / len(top_results),
        "mean_jaccard": mean_jaccard,
        "exact_match_rate": exact_count / len(top_results),
        "mrr": reciprocal_rank
    }


def main():

    reference_query = text("""
        SELECT
            incident_hour,
            incident_metadata,
            embedding::text AS embedding_text
        FROM analytics.incident_embeddings
        WHERE embedding IS NOT NULL
        ORDER BY incident_hour
    """)

    candidate_query = text("""
        SELECT
            incident_hour,
            incident_metadata,
            embedding <=> CAST(:query_vector AS VECTOR) AS distance
        FROM analytics.incident_embeddings
        WHERE incident_hour <> :incident_hour
          AND embedding IS NOT NULL
    """)

    vector_metrics = []
    hybrid_metrics = []

    evaluated_count = 0
    hybrid_candidate_count = 0

    with engine.connect() as connection:

        references = connection.execute(
            reference_query
        ).mappings().all()

        print("Total reference incidents:", len(references))

        for reference in references:

            expected_services = extract_services(
                reference["incident_metadata"]
            )

            if not expected_services:
                continue

            candidates = connection.execute(
                candidate_query,
                {
                    "query_vector": reference["embedding_text"],
                    "incident_hour": reference["incident_hour"]
                }
            ).mappings().all()

            vector_ranked = []
            hybrid_ranked = []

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

                exact_match = (
                    expected_services == retrieved_services
                )

                result = {
                    "incident_hour": candidate["incident_hour"],
                    "jaccard": jaccard,
                    "exact_match": exact_match,
                    "distance": distance
                }

                vector_ranked.append(result)

                # Hybrid retrieval considers only candidates
                # sharing at least one dataset.
                if jaccard > 0:

                    combined_score = (
                        DATASET_WEIGHT * jaccard
                        + VECTOR_WEIGHT * vector_similarity
                    )

                    hybrid_ranked.append({
                        **result,
                        "combined_score": combined_score
                    })

            vector_ranked.sort(
                key=lambda item: item["distance"]
            )

            hybrid_ranked.sort(
                key=lambda item: item["combined_score"],
                reverse=True
            )

            vector_result = calculate_metrics(vector_ranked)
            hybrid_result = calculate_metrics(hybrid_ranked)

            if vector_result and hybrid_result:

                vector_metrics.append(vector_result)
                hybrid_metrics.append(hybrid_result)

                evaluated_count += 1

                if len(hybrid_ranked) >= TOP_K:
                    hybrid_candidate_count += 1

    def average(metric_list, key):

        return sum(
            item[key] for item in metric_list
        ) / len(metric_list)

    if not evaluated_count:
        print("No incidents could be evaluated.")
        return

    print("\nALL-INCIDENT RETRIEVAL EVALUATION")
    print("=" * 65)

    print("Evaluated reference incidents:", evaluated_count)
    print(
        "References with at least 5 hybrid candidates:",
        hybrid_candidate_count
    )

    print("\nVECTOR-ONLY RETRIEVAL")
    print("-" * 65)

    for metric in [
        "hit_at_5",
        "mean_jaccard",
        "exact_match_rate",
        "mrr"
    ]:
        print(
            f"{metric}: "
            f"{average(vector_metrics, metric):.4f}"
        )

    print("\nWEIGHTED HYBRID RETRIEVAL")
    print("-" * 65)

    for metric in [
        "hit_at_5",
        "mean_jaccard",
        "exact_match_rate",
        "mrr"
    ]:
        print(
            f"{metric}: "
            f"{average(hybrid_metrics, metric):.4f}"
        )


if __name__ == "__main__":
    main()
