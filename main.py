
import os
import json
import urllib.request
import urllib.error

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="JARVIS AI")

MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTIONS = """
You are JARVIS, a helpful AI assistant.
Give clear, accurate and practical answers.
Never invent live market prices or trading signals.
Only analyse market data when it is provided.
For trading analysis, strictly follow the user's
provided supply and demand strategy rules.
Explain uncertainty and risk clearly.
"""

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)


@app.get("/")
def home():
    return {
        "status": "online",
        "message": "JARVIS AI Backend is running",
        "ai": "Google Gemini"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/chat")
def chat(request: ChatRequest):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is missing in Render"
        )

    url = (
        "https://generativelanguage.googleapis.com/"
        "v1beta/models/" + MODEL +
        ":generateContent"
    )

    prompt = SYSTEM_INSTRUCTIONS + "\n\nUser: " + request.message

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ]
    }

    try:
        data = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key
            },
            method="POST"
        )

        with urllib.request.urlopen(req, timeout=60) as response:
            result = json.loads(
                response.read().decode("utf-8")
            )

        reply = result["candidates"][0]["content"]["parts"][0]["text"]

        return {
            "status": "success",
            "reply": reply
        }

    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8")
        print("GEMINI HTTP ERROR:", e.code, error_body)

        raise HTTPException(
            status_code=502,
            detail=f"Gemini API error: HTTP {e.code}"
        )

    except Exception as e:
        print("GEMINI ERROR:", type(e).__name__, str(e))

        raise HTTPException(
            status_code=500,
            detail=f"Gemini connection error: {type(e).__name__}"
        )
