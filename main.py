import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from openai import OpenAI

app = FastAPI(title="JARVIS AI")

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "JARVIS AI Backend is running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/chat")
def chat(request: ChatRequest):
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="OPENAI_API_KEY is missing in Render"
        )

    try:
        client = OpenAI(api_key=api_key)

        response = client.responses.create(
            model="gpt-6-luna",
            instructions=(
                "You are JARVIS, a helpful AI assistant. "
                "Give clear and accurate answers. "
                "Never invent live market prices or trading signals. "
                "Only analyse market data when it is provided."
            ),
            input=request.message
        )

        return {
            "status": "success",
            "reply": response.output_text
        }

    except Exception as e:
        print("OPENAI ERROR:", type(e).__name__, str(e))
        raise HTTPException(
            status_code=500,
            detail=f"AI connection error: {type(e).__name__}"
        )
