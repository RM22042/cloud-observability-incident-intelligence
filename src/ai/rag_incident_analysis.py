
import json
import ollama

from src.ai.fetch_latest_incident import fetch_latest_incident
from src.ai.hybrid_retriever import retrieve_similar_incidents


def run_rag_analysis(user_question: str):

    print("\nFetching incident context from PostgreSQL...")

    current_incident = fetch_latest_incident()

    if current_incident is None:
        return "No incident context available."

    incident_hour = current_incident["incident_hour"]
    affected_datasets = current_incident["affected_datasets"]

    search_description = (
        f"Telemetry incident recorded at {incident_hour}, "
        f"with {current_incident['total_predicted_anomalies']} "
        f"predicted anomalies across "
        f"{', '.join(affected_datasets)}."
    )

    print("\nCurrent incident:", incident_hour)
    print("User question:", user_question)

    print("\nStarting hybrid incident retrieval...")

    results = retrieve_similar_incidents(
        query=f"{search_description} User question: {user_question}",
        affected_datasets=affected_datasets,
        top_k=5,
        exclude_incident_hour=incident_hour
    )

    if not results:
        return "No relevant historical incidents were retrieved."

    retrieved_context = []

    for index, incident in enumerate(results, start=1):

        retrieved_context.append({
            "reference": f"HIST{index:03d}",
            "incident_hour": str(incident["incident_hour"]),
            "dataset_overlap": incident["dataset_overlap"],
            "vector_similarity": incident["vector_similarity"],
            "combined_score": incident["combined_score"],
            "incident_summary": incident["incident_summary"],
            "incident_metadata": incident["incident_metadata"]
        })

    current_context = {
        "incident_hour": str(incident_hour),
        "total_predicted_anomalies":
            current_incident["total_predicted_anomalies"],
        "affected_datasets": affected_datasets,
        "service_details": current_incident["service_details"]
    }

    prompt = f"""
You are a cloud observability incident analysis assistant.

CURRENT INCIDENT CONTEXT:
{json.dumps(current_context, indent=2, default=str)}

RETRIEVED HISTORICAL INCIDENT EVIDENCE:
{json.dumps(retrieved_context, indent=2, default=str)}

USER QUESTION:
{user_question}

INSTRUCTIONS:

1. Answer the user's question using the supplied incident evidence.
2. Compare historical incidents when relevant.
3. Reference timestamps and metrics accurately.
4. Distinguish verified observations from hypotheses.
5. Do not invent metrics, events or root causes.
6. Do not treat correlation as causation.
7. Historical similarity does not prove a shared root cause.
8. Do not describe historical metrics as current measurements.
9. If evidence is insufficient, explicitly state that.
10. Recommend further investigation when appropriate.
11. Answer the actual question rather than generating an unrelated report.

"""

    print("\nSending question and incident evidence to Gemma...")

    response = ollama.chat(
        model="gemma4:e2b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "num_ctx": 8192,
            "num_predict": 3500,
            "temperature": 0.2
        }
    )

    if response.get("done_reason") == "length":
        raise RuntimeError("Gemma response was truncated.")

    explanation = response["message"]["content"]

    if not explanation.strip():
        raise RuntimeError("Gemma returned an empty response.")

    return explanation


if __name__ == "__main__":

    question = input("Ask about the incident: ")

    answer = run_rag_analysis(question)

    print("\n========== AI INCIDENT ANSWER ==========")
    print(answer)
