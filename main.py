
import os
import json
import urllib.request
import urllib.error

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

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

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY is missing in Render"
        )

    url = (
        "https://generativelanguage.googleapis.com/"
        "v1beta/models/gemini-2.5-flash-lite:generateContent"
    )

    payload = {
        "systemInstruction": {
            "parts": [{
                "text": (
                    "You are JARVIS, a helpful AI assistant. "
                    "Give clear and accurate answers. "
                    "Never invent live market prices or trading signals. "
                    "Only analyse market data when it is provided. "
                    "For trading analysis, follow the user's "
                    "provided strategy rules strictly."
                )
            }]
        },
        "contents": [{
            "parts": [{
                "text": request.message
            }]
        }],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 2048
        }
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
            result = json.loads(response.read().decode("utf-8"))

        reply = result["candidates"][0]["content"]["parts"][0]["text"]

        return {
            "status": "success",
            "reply": reply
        }

    except urllib.error.HTTPError as e:
        print("GEMINI HTTP ERROR:", e.code, e.read().decode("utf-8"))
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API error: HTTP {e.code}"
        )

    except Exception as e:
        print("GEMINI ERROR:", type(e).__name__, str(e))
        raise HTTPException(
            status_code=500,
            detail=f"AI connection error: {type(e).__name__}"
        )
