
import ollama

incident_context = """
Dataset: application-crash-rate-1
Predicted anomalies: 45
Average telemetry value: 12.5
Peak telemetry value: 492
"""

prompt = f"""
You are an experienced Cloud Incident Analyst.

Analyze the following incident context:

{incident_context}

Provide:
1. Incident Summary
2. Observed Evidence
3. Possible Interpretation
4. Recommended Investigation

Rules:
- Use only the supplied evidence.
- Do not invent missing information.
- Do not claim a confirmed root cause.
- Distinguish observations from hypotheses.
"""

response = ollama.chat(
    model="gemma4:e2b",
    messages=[
        {
            "role": "user",
            "content": prompt
        }
    ]
)

print("\nAI INCIDENT ANALYSIS\n")
print(response["message"]["content"])
