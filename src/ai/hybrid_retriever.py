
import json

from sqlalchemy import text
from sentence_transformers import SentenceTransformer

from src.ingestion.db_connection import engine


# ==========================================
# RETRIEVAL CONFIGURATION
# ==========================================

MODEL_NAME = "all-MiniLM-L6-v2"

DATASET_WEIGHT = 0.60
VECTOR_WEIGHT = 0.40

TOP_K = 5


# Load the embedding model once when imported.
embedding_model = SentenceTransformer(MODEL_NAME)


# ==========================================
# EXTRACT DATASET NAMES
# ==========================================

def extract_services(metadata):
    """
    Extract affected dataset names from incident metadata.
    """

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


# ==========================================
# GENERATE QUERY EMBEDDING
# ==========================================

def generate_query_embedding(query):
    """
    Convert a natural-language incident description
    into a normalized 384-dimensional embedding.
    """

    embedding = embedding_model.encode(
        query,
        normalize_embeddings=True
    )

    return embedding.tolist()


# ==========================================
# RETRIEVE SIMILAR INCIDENTS
# ==========================================

def retrieve_similar_incidents(
    query,
    affected_datasets=None,
    top_k=TOP_K,
    exclude_incident_hour=None
):
    """
    Retrieve historical incidents using:

    1. Weighted hybrid retrieval when affected datasets
       are provided.
    2. Vector-only retrieval when datasets are unavailable.

    exclude_incident_hour prevents an incident from
    retrieving itself during evaluation.
    """

    # Validate inputs
    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # Generate query embedding
    query_vector = generate_query_embedding(query)

    affected_datasets = set(affected_datasets or [])

    # ======================================
    # HYBRID RETRIEVAL
    # ======================================

    if affected_datasets:

        retrieval_sql = text("""
            SELECT
                incident_hour,
                incident_summary,
                incident_metadata,
                embedding <=> CAST(:query_vector AS VECTOR)
                    AS distance

            FROM analytics.incident_embeddings

            WHERE embedding IS NOT NULL

              AND (
                  CAST(:exclude_incident_hour AS TIMESTAMP) IS NULL
                  OR incident_hour <>
                     CAST(:exclude_incident_hour AS TIMESTAMP)
              )

              AND EXISTS (
                  SELECT 1
                  FROM jsonb_array_elements(
                      CASE
                          WHEN jsonb_typeof(
                              incident_metadata->'service_details'
                          ) = 'array'
                          THEN incident_metadata->'service_details'
                          ELSE '[]'::jsonb
                      END
                  ) AS service

                  WHERE service->>'dataset' = ANY(
                      CAST(:affected_datasets AS TEXT[])
                  )
              )
        """)

    # ======================================
    # VECTOR-ONLY RETRIEVAL
    # ======================================

    else:

        retrieval_sql = text("""
            SELECT
                incident_hour,
                incident_summary,
                incident_metadata,
                embedding <=> CAST(:query_vector AS VECTOR)
                    AS distance

            FROM analytics.incident_embeddings

            WHERE embedding IS NOT NULL

              AND (
                  CAST(:exclude_incident_hour AS TIMESTAMP) IS NULL
                  OR incident_hour <>
                     CAST(:exclude_incident_hour AS TIMESTAMP)
              )
        """)

    # ======================================
    # EXECUTE DATABASE QUERY
    # ======================================

    with engine.connect() as connection:

        candidates = connection.execute(
            retrieval_sql,
            {
                "query_vector": str(query_vector),
                "affected_datasets": list(affected_datasets),
                "exclude_incident_hour": exclude_incident_hour
            }
        ).mappings().all()

    # ======================================
    # CALCULATE RETRIEVAL SCORES
    # ======================================

    results = []

    for candidate in candidates:

        metadata = candidate["incident_metadata"]

        historical_datasets = extract_services(metadata)

        distance = float(candidate["distance"])

        # Convert cosine distance into a normalized
        # similarity score.
        vector_similarity = max(
            0.0,
            min(1.0, 1.0 - distance / 2.0)
        )

        # Calculate dataset overlap for hybrid mode.
        if affected_datasets:

            intersection = affected_datasets.intersection(
                historical_datasets
            )

            union = affected_datasets.union(
                historical_datasets
            )

            jaccard = (
                len(intersection) / len(union)
                if union else 0.0
            )

            combined_score = (
                DATASET_WEIGHT * jaccard
                + VECTOR_WEIGHT * vector_similarity
            )

        else:

            jaccard = None
            combined_score = vector_similarity

        results.append({

            "incident_hour": candidate["incident_hour"],

            "incident_summary": candidate["incident_summary"],

            "incident_metadata": metadata,

            "historical_datasets": sorted(
                historical_datasets
            ),

            "vector_distance": distance,

            "vector_similarity": vector_similarity,

            "dataset_overlap": jaccard,

            "combined_score": combined_score

        })

    # ======================================
    # RANK RESULTS
    # ======================================

    results.sort(
        key=lambda item: item["combined_score"],
        reverse=True
    )

    return results[:top_k]
