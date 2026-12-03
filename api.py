from schemas import RAGRequest, RAGResponse
from main import run_rag
import os
from uuid import NAMESPACE_URL, uuid5
import httpx
from fastapi import Body, FastAPI, HTTPException
from retrival import model

app = FastAPI(title = "Financial Report RAG API")

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/rag/query", response_model=RAGResponse)
def query_rag(request: RAGRequest):
    return run_rag(request.question)


@app.get("/rag/chunks/{sha1}/{chunk_id}")
def get_chunk(sha1: str, chunk_id: int):
    point_id = str(uuid5(NAMESPACE_URL, f"{sha1}:{chunk_id}"))
    url = os.environ["QDRANT_URL"].rstrip("/")

    try:
        response = httpx.get(
            f"{url}/collections/financial_reports/points/{point_id}",
            headers={"api-key": os.environ["QDRANT_API_KEY"]},
            timeout=10.0,
        )
        if response.status_code == 404:
            raise HTTPException(status_code=404, detail="Chunk not found.")
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=502, detail="Could not read chunk from Qdrant."
        ) from error

    return response.json()["result"]["payload"]


@app.patch("/rag/chunks/{sha1}/{chunk_id}")
def update_chunk(sha1: str, chunk_id: int, text: str = Body(embed=True)):
    if not text.strip():
        raise HTTPException(status_code=422, detail="Chunk text cannot be blank.")

    payload = get_chunk(sha1, chunk_id)

    vector = model.encode_document(
        [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0].tolist()

    payload["text"] = text
    point_id = str(uuid5(NAMESPACE_URL, f"{sha1}:{chunk_id}"))
    url = os.environ["QDRANT_URL"].rstrip("/")

    try:
        response = httpx.put(
            f"{url}/collections/financial_reports/points",
            headers={"api-key": os.environ["QDRANT_API_KEY"]},
            params={"wait": "true"},
            json={
                "update_mode": "update_only",
                "points": [{"id": point_id, "vector": vector, "payload": payload}],
            },
            timeout=30.0,
        )
        response.raise_for_status()
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=502, detail="Could not update chunk in Qdrant."
        ) from error

    if response.json()["result"]["status"] != "completed":
        raise HTTPException(
            status_code=502, detail="Qdrant did not confirm the update."
        )

    return get_chunk(sha1, chunk_id)


# add RAG upload: 输入PDF，自动存入向量数据库 auto-data processing
# postman

