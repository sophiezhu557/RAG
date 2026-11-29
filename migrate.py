import argparse
import json
import os
import sys
from pathlib import Path

import faiss
import httpx
from dotenv import load_dotenv


COLLECTION = "financial_reports"
COLLECTION_PATH = f"/collections/{COLLECTION}"
BATCH_SIZE = 64


def prepare_collection(client):
    response = client.get(COLLECTION_PATH)

    if response.status_code == 404:
        client.put(
            COLLECTION_PATH,
            json={"vectors": {"size": 1024, "distance": "Dot"}},
        ).raise_for_status()
        response = client.get(COLLECTION_PATH)

    response.raise_for_status()

    info = response.json()["result"]

    vectors = info["config"]["params"]["vectors"]

    if vectors.get("size") != 1024 or vectors.get("distance") != "Dot":
        raise ValueError(f"{COLLECTION} must use 1024-dimensional dot-product vectors.")

    sha1_index = info["payload_schema"].get("sha1")
    
    if sha1_index is None:
        client.put(
            f"{COLLECTION_PATH}/index",
            params={"wait": "true"},
            json={"field_name": "sha1", "field_schema": "keyword"},
        ).raise_for_status()
    elif sha1_index["data_type"] != "keyword":
        raise ValueError(f"{COLLECTION}.sha1 must have a keyword index.")


def main():
    project = Path.cwd()
    sys.path.insert(0, str(project))
    from build_index import FAISS_DIR, JSON_DIR, upload_chunks_to_qdrant
    from schemas import DocumentChunk

    json_paths = {path.stem: path for path in JSON_DIR.glob("*.json")}
    faiss_paths = {path.stem: path for path in FAISS_DIR.glob("*.faiss")}
    if not json_paths or json_paths.keys() != faiss_paths.keys():
        raise ValueError("Expected a matching FAISS file and JSON file for every report.")

    total = 0
    with httpx.Client(
        base_url=os.environ["QDRANT_URL"],
        headers={"api-key": os.environ["QDRANT_API_KEY"]},
        timeout=60.0,
    ) as client:
        prepare_collection(client)
        for sha1, json_path in sorted(json_paths.items()):
            report = json.loads(json_path.read_text(encoding="utf-8"))
            chunks = [
                DocumentChunk.model_validate(item)
                for item in report["content"]["chunks"]
            ]
            index = faiss.read_index(str(faiss_paths[sha1]))
            if (
                not isinstance(index, faiss.IndexFlat)
                or index.d != 1024
                or index.metric_type != faiss.METRIC_INNER_PRODUCT
            ):
                raise ValueError(f"{sha1}: unexpected FAISS index format.")
            if report["metainfo"]["sha1"] != sha1 or index.ntotal != len(chunks):
                raise ValueError(f"{sha1}: FAISS and JSON do not match.")
            if len({chunk.id for chunk in chunks}) != len(chunks):
                raise ValueError(f"{sha1}: duplicate chunk IDs.")

            for start in range(0, len(chunks), BATCH_SIZE):
                batch = chunks[start:start + BATCH_SIZE]
                embeddings = index.reconstruct_n(start, len(batch))
                upload_chunks_to_qdrant(client, COLLECTION, sha1, batch, embeddings)

            response = client.post(
                f"{COLLECTION_PATH}/points/count",
                json={
                    "filter": {"must": [{"key": "sha1", "match": {"value": sha1}}]},
                    "exact": True,
                },
            )
            response.raise_for_status()
            count = response.json()["result"]["count"]
            if count != len(chunks):
                raise RuntimeError(f"{sha1}: expected {len(chunks)} points, found {count}.")
            total += count
            print(f"Verified {sha1}: {count} points", flush=True)

    print(f"Migration complete: {len(json_paths)} reports, {total} points.")


if __name__ == "__main__":
    main()
