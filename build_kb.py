import json
import os
import time
from datetime import datetime, timezone
from hashlib import file_digest
from pathlib import Path
import httpx
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from docling.exceptions import ConversionError
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from build_index import build_databases, upload_chunks_to_qdrant
from parse_pdf import MDTableSerializerProvider, parse_pdf, parse_pdf_chunks


RESULTS_DIR = Path(__file__).resolve().parent / "evaluation" / "results"
PDF_UPLOAD_DIR = Path(__file__).resolve().parent / "PDFs"
COLLECTION = "financial_reports"


def build_knowledge_base(force = False):
    RESULTS_DIR.mkdir(parents=True, exist_ok = True)

    print("[1] Starting PDF parsing...", flush=True)
    start = time.perf_counter()
    parsed_pdfs = parse_pdf()
    parsing_end = time.perf_counter()
    print("[2] PDF parsing finished.", flush=True)
    
    print("[3] Starting index building...", flush=True)
    indexed_pdfs = build_databases(force = force)
    indexing_end = time.perf_counter()
    print("[4] Index building finished.", flush=True)

    metrics = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "new_pdf_count": len(set(parsed_pdfs) & set(indexed_pdfs)),
        "indexed_pdf_count": len(indexed_pdfs),
        "parsing_chunking_seconds": round(parsing_end - start, 3),
        "embedding_indexing_seconds": round(indexing_end - parsing_end, 3),
        "total_build_seconds": round(indexing_end - start, 3)
    }

    result_path = RESULTS_DIR / "kb_build_metrics.jsonl"

    with open(result_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(metrics) + "\n")

    print("\nKnowledge Base Building Metrics")
    print(json.dumps(metrics, indent=2))

    return metrics


def count_report_chunks(client, file_sha1):
    response = client.post(
        f"/collections/{COLLECTION}/points/count",
        json={
            "filter": {"must": [{"key": "sha1", "match": {"value": file_sha1}}]},
            "exact": True,
        },
    )
    response.raise_for_status()
    return response.json()["result"]["count"]


def build_cloud_knowledge_base(pdf_dir):
    pdfs = sorted(pdf for pdf in pdf_dir.glob("*.pdf") if pdf.is_file())
    if not pdfs:
        raise SystemExit(f"No PDF files found in {pdf_dir}")

    load_dotenv()
    failures = []

    with httpx.Client(
        base_url=os.environ["QDRANT_URL"],
        headers={"api-key": os.environ["QDRANT_API_KEY"]},
        timeout=60.0,
    ) as client:
        client.get(f"/collections/{COLLECTION}").raise_for_status()

        model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
        converter = DocumentConverter()
        chunker = HybridChunker(
            tokenizer=HuggingFaceTokenizer(tokenizer=model.tokenizer, max_tokens=300),
            merge_peers=True,
            repeat_table_header=True,
            serializer_provider=MDTableSerializerProvider(),
        )

        for number, pdf in enumerate(pdfs, start=1):
            print(f"[{number}/{len(pdfs)}] {pdf.name}", flush=True)

            try:
                with pdf.open("rb") as source:
                    file_sha1 = file_digest(source, "sha1").hexdigest()

                chunks, _ = parse_pdf_chunks(pdf, file_sha1, converter, chunker)
                if not chunks:
                    raise ValueError("No chunks were extracted.")

                stored = count_report_chunks(client, file_sha1)
                if stored < len(chunks):
                    for start in range(0, len(chunks), 64):
                        batch = chunks[start:start + 64]
                        vectors = model.encode_document(
                            [chunk.text for chunk in batch],
                            batch_size=1,
                            normalize_embeddings=True,
                            convert_to_numpy=True,
                        )
                        upload_chunks_to_qdrant(
                            client, COLLECTION, file_sha1, batch, vectors,
                            insert_only=True,
                        )
                    stored = count_report_chunks(client, file_sha1)

                if stored != len(chunks):
                    raise RuntimeError(
                        f"Expected {len(chunks)} chunks in Qdrant, found {stored}."
                    )

                print(f"  Verified {stored} chunks | {file_sha1}", flush=True)
            except (ConversionError, OSError, ValueError, httpx.HTTPError, RuntimeError) as error:
                failures.append(pdf.name)
                print(f"  Failed: {error}", flush=True)

    print(f"Verified {len(pdfs) - len(failures)}/{len(pdfs)} reports.")
    if failures:
        raise SystemExit("Failed PDFs: " + ", ".join(failures))

    
if __name__ == "__main__":
    build_cloud_knowledge_base(PDF_UPLOAD_DIR)