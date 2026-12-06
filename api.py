from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from uuid import NAMESPACE_URL, uuid4, uuid5
from docling.document_converter import DocumentConverter
from fastapi import Body, FastAPI, File, HTTPException, UploadFile
from build_kb import make_report_chunker, upload_pdf_to_qdrant
from main import company_mapping, databases, run_rag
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


@app.get("/rag/chunks")
def list_chunks_by_page(sha1: str, page:int):
    body = {
        "filter": {"must": [
            {"key": "sha1", "match": {"value": sha1}},
            {"key": "page", "match": {"value": page}},
        ]},
        "limit": 64,
        "with_payload": ["chunk_id", "text"],
        "with_vector": False,
    }
    chunks = []

    try:
        with httpx.Client(
            base_url=os.environ["QDRANT_URL"],
            headers={"api-key": os.environ["QDRANT_API_KEY"]},
            timeout=10.0,
        ) as client:
            while True:
                response = client.post(
                    "/collections/financial_reports/points/scroll",
                    json=body,
                )
                response.raise_for_status()
                result = response.json()["result"]
                chunks.extend(point["payload"] for point in result["points"])

                offset = result.get("next_page_offset")
                if offset is None:
                    break
                body["offset"] = offset
    except httpx.HTTPError as error:
        raise HTTPException(
            status_code=502, detail="Could not list chunks from Qdrant."
        ) from error

    chunks.sort(key=lambda chunk: chunk["chunk_id"])
    return {"sha1": sha1, "page": page, "chunks": chunks}


upload_jobs = {}
upload_worker = ThreadPoolExecutor(max_workers=1)
upload_converter = DocumentConverter()
upload_chunker = make_report_chunker(deepcopy(model.tokenizer))


def process_report(job_id, folder):
    upload_jobs[job_id] = {"status": "running"}

    try:
        with folder as temp_dir, httpx.Client(
            base_url=os.environ["QDRANT_URL"],
            headers={"api-key": os.environ["QDRANT_API_KEY"]},
            timeout=60.0,
        ) as client:
            report = upload_pdf_to_qdrant(
                Path(temp_dir) / "report.pdf",
                client, model, upload_converter, upload_chunker,
            )

        sha1 = report["sha1"]
        databases.add(sha1)
        upload_jobs[job_id] = {
            "status": "done",
            **report,
            "routable": any(row["sha1"] == sha1 for row in company_mapping),
        }
    except Exception as error:
        upload_jobs[job_id] = {"status": "failed", "message": str(error)}


def queue_pdf(file: UploadFile):
    if b"%PDF-" not in file.file.read(1024):
        raise HTTPException(status_code=415, detail="Please upload a PDF.")
    file.file.seek(0)

    folder = TemporaryDirectory()
    job_id = str(uuid4())
    try:
        with (Path(folder.name) / "report.pdf").open("wb") as target:
            copyfileobj(file.file, target)

        upload_jobs[job_id] = {"status": "queued"}
        upload_worker.submit(process_report, job_id, folder)
    except Exception:
        folder.cleanup()
        upload_jobs.pop(job_id, None)
        raise

    return {"job_id": job_id, "status": "queued"}


@app.post("/rag/reports", status_code=202)
def upload_reports(
    files: list[UploadFile] = File(
        alias="file",
        json_schema_extra={"items": {"type": "string", "format": "binary"}},
    )
):
    reports = []

    for file in files:
        try:
            result = queue_pdf(file)
        except HTTPException as error:
            result = {"status": "failed", "message": error.detail}
        except (OSError, RuntimeError) as error:
            result = {"status": "failed", "message": str(error)}

        reports.append({"filename": file.filename, **result})

    return {"reports": reports}


@app.get("/rag/reports/jobs/{job_id}")
def get_upload_status(job_id: str):
    job = upload_jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Upload job not found.")
    return job