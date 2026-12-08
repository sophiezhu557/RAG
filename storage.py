import os 
from dotenv import load_dotenv
from qcloud_cos import CosConfig, CosS3Client
import json
import faiss
import numpy as np


load_dotenv()

COS_BUCKET = os.environ.get("COS_BUCKET")

config = CosConfig(
    Region=os.environ.get("COS_REGION"),
    SecretId=os.environ.get("COS_SECRET_ID"),
    SecretKey=os.environ.get("COS_SECRET_KEY"),
    Scheme="https"
)

client = CosS3Client(config)

def list_files(prefix=""): # glob()
    files = []
    marker = ""

    while True:
        response = client.list_objects(
            Bucket=COS_BUCKET,
            Prefix=prefix,
            Marker=marker,
            MaxKeys=1000
        )

        files.extend(
            item["Key"]
            for item in response.get("Contents", [])
        )

        if response["IsTruncated"] == "false":
            break

        marker = response["NextMarker"]

    return files


def read_file(key): # open()
    response = client.get_object(
        Bucket=COS_BUCKET,
        Key=key)

    stream = response["Body"].get_raw_stream()

    try:
        return stream.read()
    finally:
        stream.close()


def load_faiss(key): # faiss.read_index()
    data = read_file(key)
    index = faiss.deserialize_index(np.frombuffer(data, dtype=np.uint8))
    return index

def load_json(key): # json.load()
    data = read_file(key)
    return json.loads(data)


if __name__ == "__main__":
    from time import perf_counter

    files = list_files("databases_qwen/")

    faiss_files = [f for f in files if f.endswith(".faiss")]

    json_files = {
        file.rsplit("/", 1)[-1][:-5]: file
        for file in files
        if file.endswith(".json")
    }

    for faiss_key in faiss_files:
        sha1 = faiss_key.rsplit("/", 1)[-1][:-6]

        if sha1 in json_files:
            json_key = json_files[sha1]
            break
    else:
        raise RuntimeError("No matching FAISS and JSON files")

    print("SHA1:", sha1)

    # Load FAISS
    start = perf_counter()

    index = load_faiss(faiss_key)

    print("FAISS loading time:", perf_counter() - start)
    print("Vector dimension:", index.d)
    print("Number of vectors:", index.ntotal)

    # Load JSON
    start = perf_counter()

    report = load_json(json_key)

    print("JSON loading time:", perf_counter() - start)

    chunks = report["content"]["chunks"]

    print("Number of chunks:", len(chunks))

    # Check consistency
    assert index.ntotal == len(chunks)

    print("FAISS and JSON matched successfully!")