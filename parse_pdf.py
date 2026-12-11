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
from schemas import DocumentChunk
from io import BytesIO
from docling.datamodel.base_models import DocumentStream
from storage import list_files, read_file, save_json 

PDF_DIR =  Path(__file__).resolve().parent / "PDFs/"
_n = 20 # parse how many PDFs this time
OUTPUT_DIR = "databases_qwen/chunked_reports/"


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

    existing_jsons = set(list_files(OUTPUT_DIR))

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

    for pdf in PDF_DIR.glob("*.pdf"):
        if pdf.stem == "674a255d82495ef40189645697460801193e5a2d":
            continue

        if len(parsed_sha1s) >= _n:
            break

        sha1 = pdf.stem
        output_path =  f"{OUTPUT_DIR}{sha1}.json"

        if output_path in existing_jsons:
            continue

        print(f"\n[{len(parsed_sha1s) + 1}/{_n}] Processing: {pdf.name}",flush=True)

        result = converter.convert(pdf)
        document = result.document
        # document.save_as_json(f"{pdf.stem}docling_debug.json")
        print("Docling parsing completed.")

        chunks = []
        
        for i, chunk in enumerate(list(chunker.chunk(dl_doc=document))):
            page_numbers = sorted({
                prov.page_no 
                for item in chunk.meta.doc_items
                for prov in (item.prov or [])
            })

            source_types = [item.label.value for item in chunk.meta.doc_items]
            stored_chunk = DocumentChunk(
                id = i,
                sha1 = pdf.stem,
                page = page_numbers[0],
                heading = chunk.meta.headings or [],
                type = "table" if "table" in source_types else "content",
                text = chunker.contextualize(chunk),
            )
            chunks.append(stored_chunk.model_dump())

        
        report = {
            "metainfo":{
                "sha1": sha1,
                "pages_amount": len(document.pages)
            },
            "content":{
                "chunks": chunks
            }
        }
        save_json(output_path, report)

        print(f"Saved {len(chunks)} chunks: {output_path}")
        parsed_sha1s.append(sha1)

    return parsed_sha1s


if __name__ == "__main__":
    parse_pdf()
