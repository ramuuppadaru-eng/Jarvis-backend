
import os
import google.generativeai as genai
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="JARVIS AI")

API_KEY = os.getenv("GEMINI_API_KEY")

if API_KEY:
    genai.configure(api_key=API_KEY)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=10000)

@app.get("/")
def home():
    return {"status": "JARVIS backend is running"}

@app.post("/chat")
def chat(request: ChatRequest):
    try:
        if not API_KEY:
            raise HTTPException(
                status_code=500,
                detail="GEMINI_API_KEY is missing"
            )

        model = genai.GenerativeModel("gemini-2.0-flash")
        response = model.generate_content(request.message)

        return {
            "status": "success",
            "reply": response.text
        }

    except HTTPException:
        raise
    except Exception as e:
        print("GEMINI ERROR:", type(e).__name__, str(e))
        raise HTTPException(
            status_code=500,
            detail=f"Gemini connection error: {type(e).__name__}"
        )
