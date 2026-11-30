
import os
import requests
from dotenv import load_dotenv

load_dotenv()

ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")

MODEL = "@cf/meta/llama-3.1-8b-instruct"


def generate_answer(prompt: str) -> str:

    if not ACCOUNT_ID or not API_TOKEN:
        raise ValueError("Cloudflare AI credentials are not configured.")

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/"
        f"{ACCOUNT_ID}/ai/run/{MODEL}"
    )

    response = requests.post(
        url,
        headers={
            "Authorization": f"Bearer {API_TOKEN.strip()}",
            "Content-Type": "application/json"
        },
        json={"prompt": prompt},
        timeout=120
    )

    if not response.ok:
        raise RuntimeError(
            f"Cloudflare API error {response.status_code}: {response.text}"
        )

    result = response.json()

    if not result.get("success"):
        raise RuntimeError(f"Cloudflare AI error: {result.get('errors')}")

    answer = result.get("result", {}).get("response", "")

    if not answer.strip():
        raise RuntimeError("Cloudflare AI returned an empty response.")

    return answer
