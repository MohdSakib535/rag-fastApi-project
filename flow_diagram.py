"""Generate an ASCII flow diagram of the RAG flow.

Usage:
  python flow_diagram.py
  python flow_diagram.py --out flow_diagram.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path


ASCII_DIAGRAM = """RAG APPLICATION FLOW (FULL)
===========================

INGESTION (Documents + YouTube)
+------------------------------------------------------+
| Streamlit UI                                         |
| - Upload documents / YouTube URL                     |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| FastAPI Documents Endpoints                          |
| - POST /api/v1/documents/upload                      |
| - POST /api/v1/documents/upload/youtube              |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| DocumentLoader                                       |
| - PyPDFLoader / TextLoader / Docx2txtLoader          |
| - YouTubeTranscriptApi                               |
| - add metadata (source, file_type)                   |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| RecursiveCharacterTextSplitter                       |
| - chunk_size / chunk_overlap from settings           |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| Embeddings                                           |
| - OpenAI or HuggingFace                              |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| VectorStoreService + Chroma Vector Store             |
| - add_documents() + persist()                        |
| - stored at CHROMA_PERSIST_DIRECTORY                 |
+------------------------------------------------------+

QUERY + RAG (Answer)
+------------------------------------------------------+
| Streamlit Chat UI                                    |
| - question, top_k, retrieval_method                  |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| FastAPI Query Endpoints                              |
| - POST /api/v1/queries/ (RAG answer)                 |
| - POST /api/v1/queries/search (retrieval only)       |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| RAGService.query() / retrieve_documents()            |
| - normalize retrieval_method                         |
| - apply score threshold when scores exist            |
| - no docs -> "No documents available"                |
| - no matches -> "I don't know"                       |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| Retriever Router                                     |
| - similarity                                         |
| - similarity_with_score (+ threshold)                |
| - mmr (fetch_k, lambda_mult)                         |
| - multiquery (LLM)                                   |
| - contextual_compression (LLM)                       |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| Retrieved Documents                                  |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| format_docs -> Prompt Template                       |
| - system + context + user question                   |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| LLM (ChatOpenAI)                                     |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| QueryResponse                                        |
| - answer + sources + metadata                        |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| Streamlit UI                                         |
| - render answer, sources, metadata                   |
+------------------------------------------------------+

RETRIEVAL DETAIL (Contextual Compression when selected)
+------------------------------------------------------+
| User Question                                        |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| Base Retriever (Chroma similarity search)            |
| - get top_k mixed documents                          |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| LLMChainExtractor                                    |
| - filter noise / keep relevant passages              |
+------------------------------------------------------+
                      |
                      v
+------------------------------------------------------+
| Compressed Docs -> Returned Context                  |
+------------------------------------------------------+

CONFIGURATION (.env / app.core.config)
+------------------------------------------------------+
| - DOCUMENT_CHUNK_SIZE / DOCUMENT_CHUNK_OVERLAP       |
| - EMBEDDING_MODEL (OpenAI or HF)                     |
| - LLM_MODEL / LLM_TEMPERATURE / LLM_MAX_TOKENS       |
| - RETRIEVAL_SEARCH_METHOD / RETRIEVAL_SCORE_THRESHOLD|
| - RETRIEVAL_MMR_FETCH_K / RETRIEVAL_MMR_LAMBDA_MULT  |
| - CHROMA_PERSIST_DIRECTORY                           |
+------------------------------------------------------+

MANAGEMENT / STATUS
+------------------------------------------------------+
| GET /api/v1/documents/list  -> collection size       |
| DELETE /api/v1/documents/clear -> clear vector store |
| GET /health -> service status                        |
+------------------------------------------------------+
"""


def build_diagram() -> str:
    return ASCII_DIAGRAM.strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Output the RAG flow ASCII diagram.")
    parser.add_argument(
        "--out",
        help="Optional output path to write the ASCII diagram (e.g., flow_diagram.txt).",
    )
    args = parser.parse_args()

    diagram = build_diagram()
    if args.out:
        Path(args.out).write_text(diagram, encoding="utf-8")
        print(f"Wrote diagram to {args.out}")
    else:
        print(diagram)


if __name__ == "__main__":
    main()
