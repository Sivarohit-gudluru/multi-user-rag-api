from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from retriever import retrieve_chunks
import ollama
import time
from typing import Dict, List

app = FastAPI(title="Production Multi-User RAG API")

# 🔹 In-memory session store (per-user conversation memory)
session_memory: Dict[str, List[dict]] = {}

MAX_HISTORY_MESSAGES = 6
MAX_CONTEXT_CHARS_PER_CHUNK = 600


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=3)
    k: int = Field(default=2, ge=1, le=5)


@app.get("/")
def home():
    return {"message": "Production Multi-User RAG API is running"}


@app.post("/chat")
def chat(request: ChatRequest):
    try:
        start_time = time.time()

        # 🔹 Initialize session if missing
        if request.session_id not in session_memory:
            session_memory[request.session_id] = []

        history = session_memory[request.session_id]

        # 🔹 Limit history window
        trimmed_history = history[-MAX_HISTORY_MESSAGES:]

        history_text = ""
        for msg in trimmed_history:
            history_text += f"{msg['role']}: {msg['content']}\n"

        # 🔹 Memory-aware retrieval query
        retrieval_query = history_text + f"user: {request.query}"

        retrieved = retrieve_chunks(retrieval_query, request.k)

        if not retrieved:
            return {
                "session_id": request.session_id,
                "query": request.query,
                "answer": "No relevant information found.",
                "sources": [],
                "latency_seconds": round(time.time() - start_time, 2)
            }

        # 🔹 Reduce context size (VERY IMPORTANT for speed)
        context_blocks = []
        for item in retrieved:
            content_preview = item["content"][:MAX_CONTEXT_CHARS_PER_CHUNK]
            context_blocks.append(f"[{item['chunk_id']}]\n{content_preview}")

        context = "\n\n".join(context_blocks)

        system_prompt = """
You are a strict research assistant.

RULES:
- Use ONLY the provided context.
- Every factual sentence MUST include citation like [1].
- Do NOT use outside knowledge.
- If answer not found, say:
  "The information is not available in the provided documents."
- Keep answers concise.
"""

        user_prompt = f"""
Conversation:
{history_text}

Context:
{context}

Question:
{request.query}

Answer with citations.
"""

        # 🔹 Faster model call
        response = ollama.chat(
            model="phi3",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            options={
                "temperature": 0.1,
                "num_predict": 120,     # 🔥 Reduced from 300
                "num_ctx": 1024         # 🔥 Lower context window
            }
        )

        answer = response["message"]["content"].strip()

        # 🔹 Update session memory
        history.append({"role": "user", "content": request.query})
        history.append({"role": "assistant", "content": answer})

        # 🔹 Trim memory
        session_memory[request.session_id] = history[-MAX_HISTORY_MESSAGES:]

        latency = round(time.time() - start_time, 2)

        return {
            "session_id": request.session_id,
            "query": request.query,
            "answer": answer,
            "sources": [
                {
                    "chunk_id": item["chunk_id"],
                    "preview": item["preview"]
                }
                for item in retrieved
            ],
            "latency_seconds": latency
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))