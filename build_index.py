import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from schemas import DocumentChunk
from storage import list_files, load_json, save_faiss

JSON_DIR = "databases_qwen/chunked_reports/"
FAISS_DIR = "databases_qwen/vector_dbs/"


def build_databases(*,force: bool = False):
    # 1. Check JSON files
    json_files = sorted([
        file for file in list_files(JSON_DIR)
        if file.endswith(".json")
    ])
    existing_faiss = set(list_files(FAISS_DIR))
    
    required_jsons = []
    for json_path in json_files:
        sha1 = Path(json_path).stem
        faiss_path = f"{FAISS_DIR}{sha1}.faiss"
        if faiss_path in existing_faiss and not force:
            print(f"Skipping {sha1}: index already exists")
            continue
        required_jsons.append(json_path)

    if not required_jsons:
        print("No new indexes to build.")
        return []

    # 2. Load Qwen only after confirming data exists
    print("Loading Qwen model...", flush=True)
    model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
    print("Device:", model.device)
    print("Qwen model loaded.", flush=True)

    # 3. Build indexes
    indexed_sha1s = []
    for json_path in required_jsons:
        sha1 = Path(json_path).stem
        faiss_path = f"{FAISS_DIR}{sha1}.faiss"

        document = load_json(json_path)

        # 从json中读取符合pydantic定义格式的chunk
        chunks = [DocumentChunk.model_validate(chunk) 
            for chunk in document["content"]["chunks"]]
        chunk_texts = [chunk.text for chunk in chunks]

        if not chunk_texts:
            print(f"Skipping {sha1}: no chunks found")
            continue

        print(f"Embedding {sha1}: {len(chunk_texts)} chunks",flush=True)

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

        assert index.ntotal == len(chunk_texts)

        save_faiss(faiss_path, index)

        print("Saved:", faiss_path, flush=True)
        indexed_sha1s.append(sha1)
    return indexed_sha1s

if __name__ == "__main__":
    build_databases()
