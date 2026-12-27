from fastapi import FastAPI

app = FastAPI(title="JARVIS AI")

@app.get("/")
def home():
    return {
        "status": "online",
        "message": "JARVIS AI Backend is running"
    }

@app.get("/health")
def health():
    return {"status": "healthy"}
