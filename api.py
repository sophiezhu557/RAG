from typing import Literal
from threading import Lock
from fastapi import FastAPI, HTTPException, Query
from schemas import RetrieveRequest, RAGRequest,RAGResponse,DocumentChunk,ChunkUpdateRequest

app = FastAPI(title = "Financial Report RAG API")
edit_lock = Lock()

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/rag/query", response_model=RAGResponse)
def query_rag(request: RAGRequest):
    from main import run_rag
    return run_rag(
        question=request.question,
        retrieval_method=request.retrieval_method,
        use_query_rewrite=request.use_query_rewrite,
        top_k=request.top_k,
        retrieve_only=True
    )


@app.post("/rag/retrieve",response_model=RAGResponse)
def retrieve_rag(request: RetrieveRequest):
    from main import run_rag
    return run_rag(
        **request.model_dump(),
        retrieve_only=True
    )


@app.get("/companies")
def get_companies():
    from main import company_mapping, available_sha1s
    companies = []
    for row in company_mapping:
        company = {
        "company_name": row["company_name"],
        "sha1": row["sha1"],
        "indexed": row["sha1"] in available_sha1s
        }
        companies.append(company)
    return companies


def get_database(sha1: str):
    from main import available_sha1s, databases
    from retrival import load_database
    # 1. Check whether the report is indexed
    if sha1 not in available_sha1s:
        raise HTTPException(
            status_code=404,
            detail="Report not indexed."
        )

    # 2. Load database if not cached
    if sha1 not in databases:
        databases.setdefault(
            sha1,
            load_database(sha1)
        )
    # 3. Return database
    return databases[sha1]


@app.get(
    "/reports/{sha1}/chunks",
    response_model=list[DocumentChunk]
)
def search_chunks(sha1: str,
                  page: int | None = Query(None, ge=1),
                    page_start: int | None = Query(None, ge=1),
                    page_end: int | None = Query(None, ge=1),
                    keyword: str | None = Query(None, min_length=1),
                    chunk_type: Literal["table", "content"] | None = None,
                    offset: int = Query(0, ge=0),
                    limit: int = Query(50, ge=1, le=200)
                ):
    if page and (page_start or page_end):
        raise HTTPException(
            status_code=422,
            detail="Use page or a page range.")
    if page_start and page_end and page_start > page_end:
        raise HTTPException(
            status_code=422,
            detail="Invalid page range.")

    start = page or page_start
    end = page or page_end

    database = get_database(sha1)
    matches = []
    for chunk in database["chunks"]:
        if start and chunk.page < start:
            continue
        if end and chunk.page > end:
            continue
        if chunk_type and getattr(chunk, "type", None) != chunk_type:
            continue
        if keyword and keyword.casefold() not in chunk.text.casefold():
            continue
        matches.append(chunk)

    return matches[offset:offset + limit]


def find_chunk(database: dict, chunk_id: int):
    for chunk in database["chunks"]:
        if chunk.id == chunk_id:
            return chunk
    raise HTTPException(status_code=404,detail="Chunk not found.")


@app.get("/reports/{sha1}/chunks/{chunk_id}", response_model=DocumentChunk)
def get_chunk(sha1: str,chunk_id: int):
    database = get_database(sha1)
    return find_chunk(database, chunk_id)


@app.patch("/reports/{sha1}/chunks/{chunk_id}",response_model=DocumentChunk)
def update_chunk(
    sha1: str,
    chunk_id: int,
    request: ChunkUpdateRequest):

    from main import databases
    from retrival import embed_chunk, apply_edits
    from storage import save_edits

    with edit_lock:
        # 1. Get original chunk
        database = get_database(sha1)
        current = find_chunk(database, chunk_id)

        # 2. Skip unchanged text
        if current.text == request.text:
            return current

        # 3. Generate new embedding
        new_vector = embed_chunk(request.text)

        # 4. Create change record
        change = {
            str(chunk_id): {
                "text": request.text,
                "vector": new_vector.tolist()
            }
        }

        # 5. Update FAISS and chunks
        updated = apply_edits(database, change)

        # 6. Merge previous edits
        updated["edits"] = {
            **database["edits"],
            **change
        }

        # 7. Save to Hugging Face
        save_edits(sha1, updated["edits"])

        # 8. Replace memory cache
        databases[sha1] = updated

        # 9. Return updated chunk
        return find_chunk(updated, chunk_id)

