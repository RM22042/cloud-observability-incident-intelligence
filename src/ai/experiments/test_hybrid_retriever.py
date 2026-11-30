
from src.ai.hybrid_retriever import retrieve_similar_incidents


query = (
    "Unusual data ingress activity with high application "
    "request rates and multiple telemetry anomalies."
)

# These dataset names represent verified telemetry context.
affected_datasets = [
    "data-ingress-rate",
    "mongodb-application-rps"
]


print("\nTESTING HYBRID INCIDENT RETRIEVAL")
print("=" * 65)

results = retrieve_similar_incidents(
    query=query,
    affected_datasets=affected_datasets,
    top_k=5,
    exclude_incident_hour="2018-04-28 04:00:00"
)

print("Retrieved incidents:", len(results))

for rank, incident in enumerate(results, start=1):

    print(f"\nRank {rank}")
    print("Incident hour:", incident["incident_hour"])
    print("Historical datasets:", incident["historical_datasets"])
    print("Dataset overlap:", incident["dataset_overlap"])
    print("Vector distance:", incident["vector_distance"])
    print("Vector similarity:", incident["vector_similarity"])
    print("Combined score:", incident["combined_score"])
    print("Summary:", incident["incident_summary"])
