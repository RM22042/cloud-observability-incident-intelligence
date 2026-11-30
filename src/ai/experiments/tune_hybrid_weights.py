
import json
from sqlalchemy import text

from src.ingestion.db_connection import engine


TOP_K = 5

WEIGHT_CONFIGS = [
    (0.20, 0.80),
    (0.40, 0.60),
    (0.60, 0.40),
    (0.80, 0.20),
    (1.00, 0.00)
]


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


def calculate_metrics(ranked):

    top = ranked[:TOP_K]

    if not top:
        return None

    mean_jaccard = sum(
        x["jaccard"] for x in top
    ) / len(top)

    exact_rate = sum(
        x["exact"] for x in top
    ) / len(top)

    mrr = 0.0

    for rank, item in enumerate(top, start=1):
        if item["exact"]:
            mrr = 1 / rank
            break

    return {
        "mean_jaccard": mean_jaccard,
        "exact_rate": exact_rate,
        "mrr": mrr
    }


def main():

    reference_query = text("""
        SELECT
            incident_hour,
            incident_metadata,
            embedding::text AS embedding_text
        FROM analytics.incident_embeddings
        WHERE embedding IS NOT NULL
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

    results = {
        weights: []
        for weights in WEIGHT_CONFIGS
    }

    with engine.connect() as connection:

        references = connection.execute(
            reference_query
        ).mappings().all()

        print("Reference incidents:", len(references))

        for reference in references:

            expected = extract_services(
                reference["incident_metadata"]
            )

            if not expected:
                continue

            candidates = connection.execute(
                candidate_query,
                {
                    "query_vector": reference["embedding_text"],
                    "incident_hour": reference["incident_hour"]
                }
            ).mappings().all()

            ranked_candidates = []

            for candidate in candidates:

                actual = extract_services(
                    candidate["incident_metadata"]
                )

                intersection = expected.intersection(actual)
                union = expected.union(actual)

                jaccard = (
                    len(intersection) / len(union)
                    if union else 0.0
                )

                # Keep only candidates sharing at least
                # one dataset with the reference.
                if jaccard == 0:
                    continue

                distance = float(candidate["distance"])

                vector_similarity = max(
                    0.0,
                    min(1.0, 1.0 - distance / 2.0)
                )

                ranked_candidates.append({
                    "jaccard": jaccard,
                    "vector_similarity": vector_similarity,
                    "exact": expected == actual
                })

            if len(ranked_candidates) < TOP_K:
                continue

            for dataset_weight, vector_weight in WEIGHT_CONFIGS:

                ranked = sorted(
                    ranked_candidates,
                    key=lambda x: (
                        dataset_weight * x["jaccard"]
                        + vector_weight * x["vector_similarity"]
                    ),
                    reverse=True
                )

                metrics = calculate_metrics(ranked)

                if metrics:
                    results[
                        (dataset_weight, vector_weight)
                    ].append(metrics)

    print("\nWEIGHT SENSITIVITY RESULTS")
    print("=" * 65)

    for weights, metric_list in results.items():

        if not metric_list:
            continue

        count = len(metric_list)

        avg_jaccard = sum(
            x["mean_jaccard"] for x in metric_list
        ) / count

        avg_exact = sum(
            x["exact_rate"] for x in metric_list
        ) / count

        avg_mrr = sum(
            x["mrr"] for x in metric_list
        ) / count

        print(
            f"\nDataset: {weights[0]:.0%} | "
            f"Vector: {weights[1]:.0%}"
        )

        print(f"Evaluated incidents: {count}")
        print(f"Mean Jaccard@5: {avg_jaccard:.4f}")
        print(f"Exact Match Rate: {avg_exact:.4f}")
        print(f"MRR: {avg_mrr:.4f}")


if __name__ == "__main__":
    main()
