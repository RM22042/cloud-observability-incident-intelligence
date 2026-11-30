from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.ai.rag_incident_analysis import run_rag_analysis

app = FastAPI(
    title="Cloud Incident Intelligence API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
    "http://localhost:5173",
    "https://cloud-observability-incident-intelligence.pages.dev"
 ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IncidentQuestion(BaseModel):
    question: str


@app.get("/")
def home():
    return {"message": "Incident Intelligence API is running"}


@app.post("/ask")
def ask_incident_question(request: IncidentQuestion):

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        answer = run_rag_analysis(request.question)

        return {
            "question": request.question,
            "answer": answer
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
