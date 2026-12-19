import os
# os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
from pathlib import Path
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer
from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer, ChunkingSerializerProvider
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer, MarkdownParams
from schemas import DocumentChunk, ChunkMetadata
from io import BytesIO
from docling.datamodel.base_models import DocumentStream
from storage import list_files, read_file, save_json, load_json
from docling_core.types.doc import DoclingDocument
from docling.datamodel.base_models import ConversionStatus

BASE_DIR = Path(__file__).resolve().parent
PDF_DIR = BASE_DIR / "PDFs"
DOCLING_DIR = BASE_DIR / "databases_qwen" / "docling_reports"
OUTPUT_DIR = "databases_qwen/chunked_reports/"
SCHEMA_VERSION = 2

class MDTableSerializerProvider(ChunkingSerializerProvider):
    def get_serializer(self, doc):
        return ChunkingDocSerializer(
            doc=doc,
            table_serializer=MarkdownTableSerializer(),
            params=MarkdownParams(compact_tables=True),
        ) 


def parse_pdf():
    # pdf_files = sorted([
    #     file for file in list_files(PDF_DIR)
    #     if file.endswith(".pdf")
    # ])

    DOCLING_DIR.mkdir(parents=True, exist_ok=True)
    existing_jsons = set(list_files(OUTPUT_DIR))
    # enriched_jsons = set(list_files(ENRICHED_DIR))

    tokenizer = HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B"),
        max_tokens=300
    ) 
    chunker = HybridChunker(
                tokenizer=tokenizer,
                merge_peers=True,
                repeat_table_header=True,
                serializer_provider = MDTableSerializerProvider()
            ) 
    # 当前hybrid chunker不支持overlap tokens

    parsed_sha1s = []
    converter = DocumentConverter()

    pdf_files = sorted(PDF_DIR.glob("*.pdf"))
    failed_sha1s = []
    
    for i, pdf in enumerate(pdf_files, start=1):
        sha1 = pdf.stem
        try:
            output_path = f"{OUTPUT_DIR}{sha1}.json"
            old_report = None
            if output_path in existing_jsons:
                old_report = load_json(output_path)
                version = old_report["metainfo"].get("schema_version", 1)

                if version >= SCHEMA_VERSION:
                    continue

            # print(f"
            # n[{len(parsed_sha1s) + 1}/{_n}] Processing: {pdf.name}",flush=True)

            # 增加缓存
            docling_path = DOCLING_DIR / f"{sha1}.json"
            if docling_path.exists():
                document = DoclingDocument.load_from_json(docling_path)
                print("Loaded cached Docling document.")

            else:
                result = converter.convert(pdf)
                if result.status != ConversionStatus.SUCCESS:
                    print(f"Parsing failed: {sha1}")
                    continue

                document = result.document
                temp_path = docling_path.with_suffix(".tmp")
                document.save_as_json(temp_path)
                temp_path.replace(docling_path)
                print("Docling parsing completed.")

            chunks = []
            
            for chunk_id, chunk in enumerate(list(chunker.chunk(dl_doc=document))):
                page_numbers = sorted({
                    prov.page_no 
                    for item in chunk.meta.doc_items
                    for prov in (item.prov or [])
                })

                source_types = [item.label.value for item in chunk.meta.doc_items]
                table_refs = list(dict.fromkeys(
                    item.self_ref
                    for item in chunk.meta.doc_items
                    if item.label.value == "table"
                ))
                stored_chunk = DocumentChunk(
                    id = chunk_id,
                    sha1 = pdf.stem,
                    page = page_numbers[0],
                    heading = chunk.meta.headings or [],
                    type = "table" if table_refs else "content",
                    text = chunker.contextualize(chunk),
                    metadata=ChunkMetadata(
                        table_refs=table_refs,
                        pages=page_numbers,
                        source_types=list(dict.fromkeys(source_types))
                    )
                )
                chunks.append(stored_chunk.model_dump())

            if old_report is not None:
                old_chunks = old_report["content"]["chunks"]

                # Verify chunk consistency
                if (
                    old_report["metainfo"]["sha1"] != sha1
                    or len(old_chunks) != len(chunks)
                    or not all(
                        old["id"] == new["id"] == idx
                        and old["text"] == new["text"]
                        and old["page"] == new["page"]
                        for idx, (old, new) in enumerate(
                            zip(old_chunks, chunks, strict=True)
                        )
                    )
                ):
                    print(f"Chunk mismatch: {sha1}")
                    continue

                # Update metadata only
                for old, new in zip(old_chunks, chunks, strict=True):

                    old["metadata"] = new["metadata"]
                    old["type"] = new["type"]

                report = old_report

            else:
                report = {
                    "metainfo": {
                        "sha1": sha1,
                        "pages_amount": len(document.pages)
                    },
                    "content": {
                        "chunks": chunks
                    }
                }

            # Update schema version
            report["metainfo"]["schema_version"] = SCHEMA_VERSION
            save_json(output_path, report)
            

            print(f"Saved {len(chunks)} chunks: {output_path}")
            parsed_sha1s.append(sha1)
    
        except Exception as e:
            failed_sha1s.append(sha1)
            print(f"Failed: {sha1} | {e}",flush=True)
            continue

    print("Completed:", len(parsed_sha1s))
    print("Failed:", failed_sha1s)

    return parsed_sha1s


if __name__ == "__main__":
    parse_pdf()
