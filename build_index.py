import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from schemas import DocumentChunk
from uuid import NAMESPACE_URL, uuid5


DATA_DIR = Path(__file__).resolve().parent
JSON_DIR = DATA_DIR / "databases_qwen" / "chunked_reports"
FAISS_DIR = DATA_DIR / "databases_qwen" / "vector_dbs"
FAISS_DIR.mkdir(parents=True, exist_ok=True)

def upload_chunks_to_qdrant(
        client, collection, file_sha1, chunks, embeddings, *, insert_only=False
):
    points = []

    for chunk, embedding in zip(chunks, embeddings, strict = True):
        point_id = str(uuid5(NAMESPACE_URL, f"{file_sha1}:{chunk.id}"))

        points.append({
            "id": point_id,
            "vector": embedding.tolist(),
            "payload": {
                "sha1": file_sha1,
                "chunk_id": chunk.id,
                "page": chunk.page,
                "text": chunk.text,
            },
        })

    body = {"points": points}
    if insert_only:
        body["update_mode"] = "insert_only"
    response = client.put(
        f"/collections/{collection}/points",
        params={"wait": "true"},
        json=body,
    )
    response.raise_for_status()

    if response.json()["result"]["status"] != "completed":
        raise RuntimeError("Qdrant did not confirm the upload.")


def build_databases(*,force: bool = False):
    # 1. Check JSON files
    json_files = list(JSON_DIR.glob("*.json"))

    # 2. Load Qwen only after confirming data exists
    print("Loading Qwen model...", flush=True)
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
    print("Device:", model.device)
    print("Qwen model loaded.", flush=True)

    # 3. Build indexes
    indexed_sha1s = []
    for json_path in json_files:
        file_sha1 = json_path.stem
        faiss_path = FAISS_DIR / f"{file_sha1}.faiss"

        with open(json_path, encoding="utf-8") as f:
            document = json.load(f)

        # 从json中读取符合pydantic定义格式的chunk
        chunks = [DocumentChunk.model_validate(chunk) 
            for chunk in document["content"]["chunks"]]
        chunk_texts = [chunk.text for chunk in chunks]

        if faiss_path.exists() and not force:
            index = faiss.read_index(str(faiss_path))
            if index.ntotal == len(chunk_texts):
                print(f"Skipping {file_sha1}: index already exists")
                continue

        print(f"Embedding {file_sha1}: {len(chunk_texts)} chunks",flush=True)

        index = None

        for start in range(0, len(chunk_texts), 20):
            chunk_text = chunk_texts[start: start + 20]
            print(f"Embedding chunks {start} to {start + 19}", flush=True)

            chunk_embeddings = model.encode_document(
                chunk_text,
                batch_size=1,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=True
            )

            print("Shape:", chunk_embeddings.shape, flush=True)
            print("Dtype:", chunk_embeddings.dtype, flush=True)

            if index is None:
                index = faiss.IndexFlatIP(chunk_embeddings.shape[1])

            index.add(chunk_embeddings)

        faiss.write_index(index, str(faiss_path))
        print("Saved:", faiss_path, flush=True)
        indexed_sha1s.append(file_sha1)
    return indexed_sha1s

if __name__ == "__main__":
    build_databases()
