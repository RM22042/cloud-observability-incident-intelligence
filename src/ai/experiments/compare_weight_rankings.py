
import json
from sqlalchemy import text

from src.ingestion.db_connection import engine


WEIGHTS = [
    (0.20, 0.80),
    (0.40, 0.60),
    (0.60, 0.40),
    (0.80, 0.20),
    (1.00, 0.00)
]

TOP_K = 5


def extract_services(metadata):

    if isinstance(metadata, str):
        metadata = json.loads(metadata)

    if not isinstance(metadata, dict):
        return set()

    return {
        item["dataset"]
        for item in metadata.get("service_details", [])
        if isinstance(item, dict) and item.get("dataset")
    }


def main():

    reference_sql = text("""
        SELECT
            incident_hour,
            incident_metadata,
            embedding::text AS embedding_text
        FROM analytics.incident_embeddings
        WHERE embedding IS NOT NULL
        ORDER BY incident_hour
    """)

    candidate_sql = text("""
        SELECT
            incident_hour,
            incident_metadata,
            embedding <=> CAST(:query_vector AS VECTOR) AS distance
        FROM analytics.incident_embeddings
        WHERE incident_hour <> :incident_hour
          AND embedding IS NOT NULL
    """)

    changed_rankings = 0
    evaluated = 0
    identical_all = 0

    with engine.connect() as connection:

        references = connection.execute(
            reference_sql
        ).mappings().all()

        for reference in references:

            expected = extract_services(
                reference["incident_metadata"]
            )

            if not expected:
                continue

            candidates = connection.execute(
                candidate_sql,
                {
                    "query_vector": reference["embedding_text"],
                    "incident_hour": reference["incident_hour"]
                }
            ).mappings().all()

            prepared = []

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

                if jaccard == 0:
                    continue

                distance = float(candidate["distance"])

                vector_similarity = max(
                    0.0,
                    min(1.0, 1.0 - distance / 2.0)
                )

                prepared.append({
                    "timestamp": str(candidate["incident_hour"]),
                    "jaccard": jaccard,
                    "vector_similarity": vector_similarity
                })

            if len(prepared) < TOP_K:
                continue

            rankings = []

            for dataset_weight, vector_weight in WEIGHTS:

                ranked = sorted(
                    prepared,
                    key=lambda x: (
                        dataset_weight * x["jaccard"]
                        + vector_weight * x["vector_similarity"]
                    ),
                    reverse=True
                )

                top_five = tuple(
                    item["timestamp"]
                    for item in ranked[:TOP_K]
                )

                rankings.append(top_five)

            evaluated += 1

            if len(set(rankings)) > 1:
                changed_rankings += 1
            else:
                identical_all += 1

    print("\nRANKING STABILITY REPORT")
    print("=" * 55)
    print("References evaluated:", evaluated)
    print("References with ranking changes:", changed_rankings)
    print("References with identical rankings:", identical_all)

    if evaluated:
        print(
            "Percentage with ranking changes:",
            f"{changed_rankings / evaluated * 100:.2f}%"
        )


if __name__ == "__main__":
    main()
