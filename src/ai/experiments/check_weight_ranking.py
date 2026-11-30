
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


def extract_services(metadata):

    if isinstance(metadata, str):
        metadata = json.loads(metadata)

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
        ORDER BY incident_hour
        LIMIT 1
    """)

    candidate_sql = text("""
        SELECT
            incident_hour,
            incident_metadata,
            embedding <=> CAST(:query_vector AS VECTOR) AS distance
        FROM analytics.incident_embeddings
        WHERE incident_hour <> :incident_hour
    """)

    with engine.connect() as connection:

        reference = connection.execute(
            reference_sql
        ).mappings().first()

        expected = extract_services(
            reference["incident_metadata"]
        )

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
            "timestamp": candidate["incident_hour"],
            "jaccard": jaccard,
            "vector_similarity": vector_similarity
        })

    rankings = {}

    for dataset_weight, vector_weight in WEIGHTS:

        ranked = sorted(
            prepared,
            key=lambda item: (
                dataset_weight * item["jaccard"]
                + vector_weight * item["vector_similarity"]
            ),
            reverse=True
        )

        top_five = [
            str(item["timestamp"])
            for item in ranked[:5]
        ]

        rankings[(dataset_weight, vector_weight)] = top_five

        print(
            f"\nDataset {dataset_weight:.0%} | "
            f"Vector {vector_weight:.0%}"
        )

        for rank, timestamp in enumerate(top_five, start=1):
            print(f"{rank}. {timestamp}")

    unique_rankings = {
        tuple(ranking)
        for ranking in rankings.values()
    }

    print("\nRANKING COMPARISON")
    print("=" * 50)
    print("Distinct top-five rankings:", len(unique_rankings))

    if len(unique_rankings) == 1:
        print("All five configurations produced identical rankings.")
    else:
        print("The ranking changes with the weighting configuration.")


if __name__ == "__main__":
    main()
