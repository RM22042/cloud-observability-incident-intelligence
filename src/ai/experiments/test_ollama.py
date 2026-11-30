import ollama

response = ollama.chat(
    model="gemma4:e2b",
    messages=[
        {
            "role": "user",
            "content": "Explain what cloud telemetry means."
        }
    ]
)

print("\nAI RESPONSE:")
print(response["message"]["content"])