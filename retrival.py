from hashlib import sha1
import json
import os
from pathlib import Path
import httpx
import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from schemas import DocumentChunk, RetrievedChunk
from query_rewrite import rewrite_query

load_dotenv()

# client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")

DATA_DIR = Path(__file__).resolve().parent / "databases_qwen"
JSON_DIR = DATA_DIR / "chunked_reports"
FAISS_DIR = DATA_DIR / "vector_dbs"


def load_databases():
    databases = {}

    for json_path in JSON_DIR.glob("*.json"):
        file_sha1 = json_path.stem
        faiss_path = FAISS_DIR / f"{file_sha1}.faiss"
        
        with open(json_path, encoding="utf-8") as f:
            document = json.load(f)

        if document["metainfo"]["sha1"] != file_sha1:
                    raise ValueError(f"SHA1 mismatch: {json_path.name}")
        
        index = faiss.read_index(str(faiss_path))
        # chunks = document["content"]["chunks"]
        chunks = [DocumentChunk.model_validate(chunk) 
                  for chunk in document["content"]["chunks"]]

        # check
        if index.ntotal != len(chunks):
                    raise ValueError(
                        f"Index mismatch for {file_sha1}: "
                        f"{index.ntotal} vectors, {len(chunks)} chunks"
                    )
        
        databases[file_sha1] = {
            "index": index,
            "chunks": chunks
        }
    return databases


# 2. Generate query embedding
def embed_query(query):
    return model.encode_query(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )


# 3. Vector search and parent page retrieval
def search_qdrant(query_vector, file_sha1, top_k=5):
    url = os.environ["QDRANT_URL"].rstrip("/")

    response = httpx.post(
        f"{url}/collections/financial_reports/points/query",
        headers={"api-key": os.environ["QDRANT_API_KEY"]},
        json={
            "query": query_vector[0].tolist(),
            "filter": {
                "must": [
                    {"key": "sha1", "match": {"value": file_sha1}}
                ]
            },
            "limit": top_k,
            "with_payload": ["sha1", "chunk_id", "page", "text"],
            "params": {"exact": True},
        },
        timeout=30.0,
    )
    response.raise_for_status()

    chunks = []
    for point in response.json()["result"]["points"]:
        payload = point["payload"]
        chunks.append(
            RetrievedChunk(
                sha1=payload["sha1"],
                id=payload["chunk_id"],
                page=payload["page"],
                text=payload["text"],
                score=point["score"],
            )
        )
    return chunks


def retrieve(
    query,
    company_query_list,
    top_k=5,
    databases=None
    ):

    query_vector = embed_query(query)
    selected_chunks = {}

    for company in company_query_list:
        company_name = company["company_name"]
        file_sha1 = company["sha1"]

        chunks = search_qdrant(query_vector, file_sha1, top_k)
        selected_chunks.setdefault(company_name, []).extend(chunks)

    return selected_chunks       
