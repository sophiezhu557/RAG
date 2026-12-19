from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from schemas import DocumentChunk, RetrievedChunk
from storage import list_files, load_faiss, load_json, load_edits
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor #用于并行加载vectors
import re
from rank_bm25 import BM25Okapi
import faiss


load_dotenv()

model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")

JSON_DIR = "databases_qwen/chunked_reports/"
FAISS_DIR = "databases_qwen/vector_dbs/"


def get_available_sha1s():
    faiss_sha1s = {
        Path(file).stem
        for file in list_files(FAISS_DIR)
        if file.endswith(".faiss")
    }
    json_sha1s = {
        Path(file).stem 
        for file in list_files(JSON_DIR)
        if file.endswith(".json")
    }
    available_sha1s = json_sha1s & faiss_sha1s
    return available_sha1s
    

def load_base_database(sha1):
    print(f"Cache miss: {sha1}")

    start = perf_counter()

    faiss_path = f"{FAISS_DIR}{sha1}.faiss"
    json_path = f"{JSON_DIR}{sha1}.json"

    t = perf_counter()
    document = load_json(json_path) 
    print(f"JSON loading: {perf_counter() - t:.2f}s")

    if document["metainfo"]["sha1"] != sha1:
                raise ValueError(f"SHA1 mismatch: {json_path}")

    t = perf_counter()
    index = load_faiss(faiss_path)
    print(f"FAISS loading: {perf_counter() - t:.2f}s")

    chunks = [DocumentChunk.model_validate(chunk) 
                for chunk in document["content"]["chunks"]]

    # check
    if index.ntotal != len(chunks):
        raise ValueError(
            f"Index mismatch for {sha1}: "
            f"{index.ntotal} vectors, {len(chunks)} chunks")

        
    elapsed = perf_counter() - start

    print(f"Database loading time: {elapsed:.2f}s")

    return {
        "index": index,
        "chunks": chunks
    }


def load_database(sha1):
    database = load_base_database(sha1)
    edits = load_edits(sha1)
    updated_database = apply_edits(
        database,
        edits
    )
    updated_database["edits"] = edits
    return updated_database


def load_required_databases(indexed_companies, databases, max_workers=4):
    start = perf_counter()
    required_sha1s = {company["sha1"] for company in indexed_companies}

    missing_sha1s = required_sha1s - databases.keys()
    print(f"Required reports: {len(required_sha1s)}")
    print(f"Cache hits: {len(required_sha1s) - len(missing_sha1s)}")
    print(f"Cache misses: {len(missing_sha1s)}")

    if missing_sha1s:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                sha1: executor.submit(load_database, sha1)
                for sha1 in missing_sha1s
            }

            for sha1, future in futures.items():
                databases.setdefault(sha1, future.result())

    print(f"Total loading time: {perf_counter() - start:.2f}s")


# For dense search: Generate query embedding
def embed_query(query):
    return model.encode_query(
        [query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )


def dense_search(query_vector, index, top_k):
    scores, indices = index.search(query_vector, k=top_k)
    return [
        (int(idx), float(score))
        for idx, score in zip(indices[0], scores[0]) 
    ]


# For BM25
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def build_bm25(chunks):
    tokenized_corpus = [tokenize(chunk.text) for chunk in chunks]
    if not any(tokenized_corpus):
        return None
    return BM25Okapi(tokenized_corpus)


def get_bm25(database):
    if "bm25" not in database:
        database["bm25"] = build_bm25(database["chunks"])
    return database["bm25"]


def bm25_search(query, database, top_k):
    bm25 = get_bm25(database)
    query_tokens = tokenize(query)
    if bm25 is None or not query_tokens:
        return []
    
    scores = bm25.get_scores(query_tokens)

    # 保留存在关键词匹配的 chunks
    results = []
    for idx, frequencies in enumerate(bm25.doc_freqs):
        if set(query_tokens).intersection(frequencies): # 检查 Query 和 Chunk 有没有共同的单词。
            results.append((idx, float(scores[idx])))

    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def rrf(dense_results, bm25_results, top_k=5, k=60):
    rrf_scores = {}

    for rank, (idx, score) in enumerate(dense_results):
        if idx not in rrf_scores:
            rrf_scores[idx] = 0
        rrf_scores[idx] += 1 / (k + rank)

    for rank, (idx, score) in enumerate(bm25_results):
        if idx not in rrf_scores:
            rrf_scores[idx] = 0
        rrf_scores[idx] += 1 / (k + rank)

    results = list(rrf_scores.items())
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def expand_neighbors(results, chunks):
    scores = {idx: score for idx, score in results if idx >= 0}
    seen = set()
    expanded = []

    for idx in scores:
        if idx <0:
            continue
        center = chunks[idx]

        # for table chunks:
        table_refs = set(center.metadata.table_refs)

        if table_refs: # expand the whole table
            positions = []
            for pos, chunk in enumerate(chunks):
                candidate_refs = chunk.metadata.table_refs
                if table_refs.intersection(candidate_refs):
                    positions.append(pos)

        else: # simple expand Previous, current and next chunk
            positions = range(max(0, idx - 1), min(len(chunks), idx + 2))

        for pos in positions:
            # Remove duplicates
            if pos in seen:
                continue

            neighbor = chunks[pos]

            if not table_refs and pos != idx:
                if pos in scores:
                    continue
                if neighbor.page != center.page:
                    continue

                h1 = center.heading
                h2 = neighbor.heading

                if h1 and h2 and h1 != h2:
                    continue

            source_id = (None if pos in scores else center.id)
            expanded.append((pos, scores.get(pos), source_id))
            seen.add(pos)
    return expanded


# 3. Vector search and parent page retrieval
def retrieve(
    query,
    indexed_companies,
    databases,
    top_k=5,
    method = "dense",
    expand_context=False):

    if method not in {"dense", "bm25", "hybrid"}:
        raise ValueError(f"Unsupported method: {method}")

    selected_chunks = {}
    load_required_databases(indexed_companies, databases)

    if method in {"dense", "hybrid"}:
        query_vector = embed_query(query)

    for company in indexed_companies:
        company_name = company["company_name"]
        file_sha1 = company["sha1"]

        database = databases[file_sha1]
        index = database["index"]
        chunks = database["chunks"]

        if method == "dense":
            results = dense_search(
                query_vector,
                index,
                top_k)
            
        elif method == "bm25":
            results = bm25_search(
                query,
                database,
                top_k
            )

        elif method == "hybrid":
            candidate_k = top_k * 4
            dense_result = dense_search(
                query_vector,
                index,
                candidate_k)
            bm25_result = bm25_search(
                query,
                database,
                candidate_k)
            results = rrf(
                dense_result,
                bm25_result,
                top_k=top_k)

        
        if expand_context:
            items = expand_neighbors(results, chunks)
        else:
            items = [(idx, score, None)
                for idx, score in results
                if idx >= 0]
            
        selected_chunks.setdefault(company_name, [])
        for idx, score, source_id in items:
            chunk = chunks[idx]
            selected_chunk = RetrievedChunk(
                sha1 = file_sha1,
                page = chunk.page,
                text = chunk.text,
                id = chunk.id,
                score = score,
                expanded_from=source_id
            )
            selected_chunks[company_name].append(selected_chunk)
    return selected_chunks       


def embed_chunk(text):
    embedding = model.encode_document(
        [text],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True
    )
    return embedding[0]


def apply_edits(database, edits):
    if not edits:
        return database

    old_index = database["index"]
    chunks = database["chunks"].copy()
    vectors = old_index.reconstruct_n(0, old_index.ntotal)

    for position, chunk in enumerate(chunks):
        edit = edits.get(str(chunk.id))
        if edit is None:
            continue
        # 更新json文本
        chunks[position] = chunk.model_copy(
            update={"text": edit["text"]}
        )
        # 更新faiss向量
        vectors[position] = edit["vector"]
    new_index = faiss.IndexFlatIP(old_index.d)
    new_index.add(vectors)
    return {"index": new_index,"chunks": chunks}


if __name__ == "__main__":
    from company_router import (
        load_company_mapping,
        identify_companies,
    )

    available_sha1s = get_available_sha1s()
    databases = {}

    # Load once
    company_mapping = load_company_mapping()
    
    # # Test query
    queries = ["What was Compagnie Financière Tradition's reported consolidated revenue in 2022?",
             "reported consolidated revenue in 2022."]
    
    company_list = identify_companies(
                queries[0],
                company_mapping
            )
    
    indexed_companies = [
            company for company in company_list
            if company["sha1"] in available_sha1s
        ]
    
    for query in queries:
        context = retrieve(
            query=query,
            indexed_companies=indexed_companies,
            top_k=5,
            databases=databases
        )

        for company_name, chunks in context.items():
            print(f"Company: {company_name}")

            for chunk in chunks:
                print(f"Score: {chunk.score}")
                print(f"Expanded from: {chunk.expanded_from}")
                print(chunk.text[:300])
