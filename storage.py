import os
import json
import faiss
import numpy as np
from pathlib import Path
from tempfile import TemporaryDirectory
from dotenv import load_dotenv
from huggingface_hub import HfApi


load_dotenv()


client = HfApi(
    endpoint="https://huggingface.co",
    token=os.environ.get("HF_TOKEN")
)

HF_BUCKET = os.environ.get("HF_BUCKET")
EDITS_DIR = "databases_qwen/edits/"

def edits_key(sha1):
    return f"{EDITS_DIR}{sha1}.json"

def load_edits(sha1):
    key = edits_key(sha1)
    if key not in list_files("databases_qwen/"):
        return {}
    return load_json(key)

def save_edits(sha1, edits):
    key = edits_key(sha1)
    save_json(key, edits)

    
def list_files(prefix=""): # glob()
    files = [
        item.path
        for item in client.list_bucket_tree(
            HF_BUCKET,
            prefix=prefix.rstrip("/"),
            recursive=True,
        )
        if item.type == "file"  
    ]
    return files


def read_file(key):
    with TemporaryDirectory() as tmp_dir:
        local_path = (Path(tmp_dir) / Path(key).name).resolve()

        client.download_bucket_files(
            HF_BUCKET,
            files=[(key, str(local_path))],
            raise_on_missing_files=True
        )

        if not local_path.exists():
            raise FileNotFoundError(
                f"Downloaded file not found: {local_path}"
            )

        return local_path.read_bytes()
    

def load_faiss(key):  # faiss.read_index()
    data = read_file(key)
    index = faiss.deserialize_index(
        np.frombuffer(data, dtype=np.uint8)
    )
    return index


def load_json(key):  # json.load()
    data = read_file(key)
    return json.loads(data)


def write_file(key, data):
    client.batch_bucket_files(
        bucket_id = HF_BUCKET,
        add = [(data, key)])


def save_json(key, document):
    data = json.dumps(document, ensure_ascii=False, indent = 2).encode("utf-8")
    write_file(key, data)


def save_faiss(key, index):
    data = faiss.serialize_index(index).tobytes()
    write_file(key, data)



# if __name__ == "__main__":
    # from time import perf_counter

    # files = list_files("databases_qwen/")

    # faiss_files = [f for f in files if f.endswith(".faiss")]

    # json_files = {
    #     file.rsplit("/", 1)[-1][:-5]: file
    #     for file in files
    #     if file.endswith(".json")
    # }

    # for faiss_key in faiss_files:
    #     sha1 = faiss_key.rsplit("/", 1)[-1][:-6]

    #     if sha1 in json_files:
    #         json_key = json_files[sha1]
    #         break
    # else:
    #     raise RuntimeError("No matching FAISS and JSON files")

    # print("SHA1:", sha1)

    # # Load FAISS
    # start = perf_counter()

    # index = load_faiss(faiss_key)

    # print("FAISS loading time:", perf_counter() - start)
    # print("Vector dimension:", index.d)
    # print("Number of vectors:", index.ntotal)

    # # Load JSON
    # start = perf_counter()

    # report = load_json(json_key)

    # print("JSON loading time:", perf_counter() - start)

    # chunks = report["content"]["chunks"]

    # print("Number of chunks:", len(chunks))

    # # Check consistency
    # assert index.ntotal == len(chunks)

    # print("FAISS and JSON matched successfully!")

    