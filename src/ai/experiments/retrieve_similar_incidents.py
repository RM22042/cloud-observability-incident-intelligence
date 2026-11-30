
from sentence_transformers import SentenceTransformer
from sqlalchemy import text

from src.ingestion.db_connection import engine


def retrieve_similar_incidents(query_text, top_k=5):

    print("\nLoading embedding model...")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating query embedding...")

    query_vector = model.encode(
        query_text,
        normalize_embeddings=True
    )

    vector_string = "[" + ",".join(
        str(float(value)) for value in query_vector
    ) + "]"

    query = text("""
        SELECT
            embedding_id,
            incident_hour,
            incident_summary,
            incident_metadata,
            embedding <=> CAST(:query_vector AS VECTOR)
                AS cosine_distance
        FROM analytics.incident_embeddings
        ORDER BY embedding <=> CAST(:query_vector AS VECTOR)
        LIMIT :top_k
    """)

    with engine.connect() as connection:
        results = connection.execute(
            query,
            {
                "query_vector": vector_string,
                "top_k": top_k
            }
        ).mappings().all()

    print("\n========== SIMILAR INCIDENTS ==========")

    for index, incident in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("Incident time:", incident["incident_hour"])
        print("Cosine distance:", incident["cosine_distance"])
        print("Summary:", incident["incident_summary"])

    return results


if __name__ == "__main__":

    search_description = (
        "Unusual data ingress activity with "
        "high application request rates "
        "and multiple telemetry anomalies."
    )

    retrieve_similar_incidents(search_description)
