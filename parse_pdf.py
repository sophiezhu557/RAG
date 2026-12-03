import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
from pathlib import Path
from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from transformers import AutoTokenizer
from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer, ChunkingSerializerProvider
from docling_core.transforms.serializer.markdown import MarkdownTableSerializer, MarkdownParams
from schemas import DocumentChunk

DATA_DIR = Path(__file__).resolve().parent
PDF_DIR = DATA_DIR / "PDFs"
_n = 20 # parse how many PDFs this time
OUTPUT_DIR = DATA_DIR / "databases_qwen" / "chunked_reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class MDTableSerializerProvider(ChunkingSerializerProvider):
    def get_serializer(self, doc):
        return ChunkingDocSerializer(
            doc=doc,
            table_serializer=MarkdownTableSerializer(),
            params=MarkdownParams(compact_tables=True),
        ) 


def parse_pdf_chunks(pdf, file_sha1, converter, chunker):
    document = converter.convert(pdf).document
    chunks = []

    for chunk_id, chunk in enumerate(chunker.chunk(dl_doc=document)):
        page_numbers = [
            prov.page_no
            for item in chunk.meta.doc_items
            for prov in (item.prov or [])
        ]

        if not page_numbers:
            raise ValueError(f"Chunk {chunk_id} in {pdf.name} has no source page.")

        source_types = [item.label.value for item in chunk.meta.doc_items]
        chunks.append(DocumentChunk(
            id=chunk_id,
            sha1=file_sha1,
            page=min(page_numbers),
            heading=chunk.meta.headings or [],
            type="table" if "table" in source_types else "content",
            text=chunker.contextualize(chunk),
        ))

    return chunks, len(document.pages)


def parse_pdf():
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
    for i, pdf in enumerate(PDF_DIR.glob("*.pdf")):

        if i > _n:
            break 

        output_path = OUTPUT_DIR / f"{pdf.stem}.json"

        if output_path.exists():
            continue

        chunks, pages_amount = parse_pdf_chunks(pdf, pdf.stem, converter, chunker)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump({
                "metainfo":{
                    "sha1": pdf.stem,
                    "pages_amount": pages_amount
                },
                "content":{
                    "chunks": [chunk.model_dump() for chunk in chunks]
                }
            },
            f,
            ensure_ascii = False,
            indent=2)

        print(f"Saved {len(chunks)} chunks: {output_path}")
        parsed_sha1s.append(pdf.stem)
    return parsed_sha1s


if __name__ == "__main__":
    parse_pdf()
