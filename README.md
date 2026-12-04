# Local Mini RAG Document Question Answering System

A local-first Retrieval-Augmented Generation (RAG) project that turns technical documents into a searchable knowledge base. The system currently includes document ingestion, structure-aware chunking, multilingual embeddings, persistent vector storage, and semantic retrieval.

> **Current status:** Sections 1–4 are implemented and validated. Grounded answer generation and integration with HADOTA are the remaining project stages.

## Overview

The project is being built as a modular RAG pipeline. Each component consumes the validated artifacts produced by the previous component, so document processing and indexing are not repeated during normal retrieval.

```text
Source Documents
      |
      v
Section 1 — Document Ingestion & Text Extraction
      |
      v
Document and Page Records
      |
      v
Section 2 — Structure-Aware Text Chunking
      |
      v
Chunk Records
      |
      v
Section 3 — Embeddings & Persistent Vector Database
      |
      v
Multilingual E5 Embeddings
      |
      v
Persistent ChromaDB Collection
      |
      v
Section 4 — Semantic Retrieval
      |
      v
Ranked Chunks with Source Metadata
      |
      v
Section 5 — Grounded Answer Generation and Source Attribution (planned)
      |
      v
Section 6 — Evaluation and HADOTA Integration (planned)
```

The current implementation runs locally and uses a local persistent vector database. It does not depend on a hosted vector database or cloud inference service.

## Implementation Progress

### Section 1 — Document Ingestion & Text Extraction

Implemented a reproducible ingestion pipeline for PDF, Markdown, and plain-text documents.

- Discovers supported files and applies input safety checks.
- Extracts native text from PDF, Markdown, and TXT files.
- Creates page-level records for PDFs and logical-page records for Markdown and TXT sources.
- Validates document, page, and ingestion records with Pydantic.
- Generates deterministic document identifiers and SHA-256 hashes.
- Detects duplicate, unchanged, and updated documents.
- Persists document and page records as JSONL with atomic replacement and rollback handling.
- Provides a CLI entry point and automated tests.

**Scope note:** PDF extraction is based on embedded text. OCR for scanned or image-only PDFs is not part of the current implementation.

### Section 2 — Structure-Aware Text Chunking

Implemented and compared two chunking strategies using the processed page records.

- Fixed-window chunking as a baseline.
- Recursive Markdown-aware chunking that respects headings, paragraphs, lists, tables, fenced code blocks, and horizontal rules.
- Preserves document IDs, page numbers, source offsets, section paths, chunking configuration, and content hashes.
- Validates chunk records and persists them as JSONL.

The recorded corpus contained six Markdown documents, six page records, and 118,204 source characters.

| Metric | Fixed-window | Recursive Markdown |
|---|---:|---:|
| Chunks generated | 119 | 228 |
| Source coverage | 100.00% | 100.00% |
| Structural preservation | 94.46% | 98.78% |
| Integrity errors | 0 | 0 |

`recursive_markdown` was selected as the primary strategy based on the recorded corpus comparison. Fixed-window chunking remains available as a baseline.

### Section 3 — Embeddings & Persistent Vector Database

Implemented the embedding-generation and persistent vector-storage layer.

**Embedding configuration**

- Model: `intfloat/multilingual-e5-base`
- Pinned revision: `ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610`
- Embedding dimension: 768
- Data type: `float32`
- L2 normalization: enabled
- Document prefix: `passage: `
- Query prefix: `query: `
- Maximum sequence length: 512 tokens

**Embedding validation**

| Metric | Recorded result |
|---|---:|
| Source chunks | 228 |
| Generated embeddings | 228 |
| Embedding matrix | `(228, 768)` |
| Zero vectors | 0 |
| Non-finite values | 0 |
| Mean L2 norm | 1.0 |
| Maximum passage input length | 452 tokens |
| Token-limit overflows | 0 |

**Vector database**

- ChromaDB persistent client.
- Collection: `hadota_chunks_e5_base_v1`.
- Distance metric: cosine.
- External embedding generation; ChromaDB embedding function is disabled.
- Persistence path: `data/knowledge_base/vector_store/chroma/`.

The 228 records were indexed with source metadata. The collection was reopened through a new persistent client, its identifiers were checked against the source chunk IDs, and re-indexing was tested for idempotency. No duplicate records were created.

### Section 4 — Semantic Retrieval

Implemented a retrieval layer that connects the existing embedding subsystem to the existing ChromaDB collection.

- Reuses the configured E5 model, pinned revision, embedding encoder, and model manager.
- Validates incoming queries and `top_k` values.
- Applies the `query: ` prefix exactly once.
- Validates query vectors for dimension, data type, finite values, non-zero content, and normalization.
- Loads the existing ChromaDB collection without creating a new one.
- Uses precomputed `query_embeddings` with configurable Top-K search and cosine distance.
- Returns structured results containing `chunk_id`, `document_id`, `text`, `metadata`, and `distance`.
- Preserves ChromaDB ranking and source metadata.
- Handles invalid input, malformed responses, empty results, and storage or retrieval failures.
- Keeps retrieval read-only: it does not regenerate document embeddings or modify the indexed collection.

The public retrieval interface is:

```python
RetrievalService.retrieve(
    query: str,
    top_k: int = 5,
) -> list[RetrievalResult]
```

`top_k` accepts integer values from 1 through 20. Lower cosine distance ranks a result closer to the query; distance is not a probability or calibrated confidence score.

## Retrieval Experiments

The real-corpus experiments used the existing knowledge base of 228 chunks across six English-script documents.

Five positive queries and one negative-control query were evaluated manually:

| Query type | Example | Observed result |
|---|---|---|
| English conceptual | Runtime integration boundaries | Expected evidence ranked first |
| English technical | `max_new_tokens` mapping | Exact `num_predict` mapping ranked first |
| Arabic | Arabic question about `max_new_tokens` | Relevant English source ranked first |
| Mixed language | `ContextWindowManager` and `prompt_budget` | Relevant English source and formula ranked first |
| English contextual | Structured output validation before storage | Supporting evidence ranked first |
| Negative control | Water-cycle question unrelated to the corpus | Nearest neighbors returned, but none was meaningful |

**Observed results:** all five positive queries retrieved their expected evidence at Rank 1. The tested Arabic and mixed-language queries retrieved relevant English source chunks. Three repeated runs of the same English conceptual query returned identical ordered chunk IDs and distances under the same setup.

**Important limitation:** the retriever currently returns nearest neighbors even when no meaningful match exists. No calibrated distance threshold or reliable abstention behavior has been established. The experiment set is small and manually assessed; it is not a comprehensive retrieval benchmark, and no formal `Recall@K`, `MRR`, or `nDCG@K` results are claimed.

## Validation Snapshot

The latest recorded test outputs are:

| Test scope | Result |
|---|---:|
| Focused retrieval and ChromaDB adapter tests | 90 passed, 11 warnings |
| Full project test suite | 816 passed, 0 failed, 28 warnings |

The warnings were ChromaDB deprecation warnings related to legacy embedding-function configuration. These test results are snapshots from the recorded development environment and may change as the repository evolves.

The existing persistent collection was verified to contain 228 records after retrieval. The stored vectors matched the processed embedding artifact numerically within `1e-7`; the maximum absolute difference was approximately `1.49e-08`. The comparison was not bit-for-bit identical. Instrumented retrieval verified one query encoding, zero document-batch encodings, one existing-collection load, one vector query, and zero collection-creation calls.

## Technology Stack

- **Language:** Python 3.13
- **Data validation:** Pydantic
- **Document extraction:** PyMuPDF, native Markdown and TXT parsing
- **Chunking:** Custom fixed-window and recursive Markdown chunking
- **Embeddings:** Sentence Transformers, `intfloat/multilingual-e5-base`
- **Vector database:** ChromaDB
- **Numerical processing:** NumPy
- **Testing:** pytest
- **Experimentation:** Jupyter Notebook

## Repository Structure

```text
.
├── app/
│   ├── ingestion/
│   ├── chunking/
│   ├── embeddings/
│   ├── vector_store/
│   └── retrieval/
├── data/
│   └── knowledge_base/
│       ├── raw/
│       ├── processed/
│       │   ├── documents.jsonl
│       │   ├── pages.jsonl
│       │   ├── chunks.jsonl
│       │   └── embeddings/
│       │       ├── embeddings.npz
│       │       └── manifest.json
│       └── vector_store/
│           └── chroma/
├── notebooks/
│   ├── 01_document_loading_and_text_extraction.ipynb
│   ├── 02_text_chunking.ipynb
│   ├── 03_embeddings_and_vector_database.ipynb
│   └── 04_semantic_retrieval.ipynb
├── reports/
│   └── 3_embedding_report.json
├── tests/
│   ├── ingestion/
│   ├── chunking/
│   ├── embeddings/
│   ├── vector_store/
│   └── retrieval/
└── README.md
```

Generated local data and the persistent ChromaDB directory may be excluded from version control depending on repository size and data policies. The structure above shows the logical project layout; optional files may differ in a local checkout.

## Running Tests

Run commands from the repository root using the project's configured Python environment.

```powershell
python -m pytest tests -q
```

Open the implementation notebooks in sequence:

```text
notebooks/01_document_loading_and_text_extraction.ipynb
notebooks/02_text_chunking.ipynb
notebooks/03_embeddings_and_vector_database.ipynb
notebooks/04_semantic_retrieval.ipynb
```

The persistent ChromaDB collection must already exist for retrieval. The retrieval layer intentionally loads the existing collection rather than creating or rebuilding it.

## Planned Sections

### Section 5 — Grounded Answer Generation & Source Attribution

The next implementation stage will connect semantic retrieval to the local Qwen model through the existing Ollama runtime. It will construct a bounded context from retrieved chunks, preserve each chunk's source metadata, and generate answers grounded in the retrieved evidence.

Planned behavior includes:

- Build a context assembly component that keeps each text chunk attached to its source metadata.
- Reuse the existing HADOTA/Ollama runtime integration rather than creating a second LLM client.
- Design a RAG prompt that instructs the model to answer from supplied context and clearly state when the available evidence is insufficient.
- Produce source references using real document and section metadata; do not invent citations.
- Define and validate a structured answer contract for the answer and its supporting sources.
- Test answerable, partially answerable, multi-chunk, and unanswerable questions.

This stage will not assume that every non-empty retrieval result is relevant. The current negative-control experiment showed why retrieved evidence must be inspected and why cosine distance must not be treated as confidence.

### Section 6 — RAG Evaluation & HADOTA Integration

The final implementation stage will evaluate retrieval and answer generation separately, then integrate the completed RAG capability into HADOTA without breaking its existing general-chat behavior.

Planned work includes:

- Create a small, traceable QA evaluation set covering answerable, unanswerable, Arabic, English, mixed-language, and multi-chunk questions.
- Evaluate retrieval using relevance labels and appropriate metrics such as `Recall@K`, `MRR`, and `nDCG@K` where the dataset supports them.
- Evaluate generated answers for evidence support, correctness against reference answers, citation accuracy, and appropriate abstention.
- Measure retrieval latency, generation latency, and end-to-end response time separately.
- Add regression tests for weak or irrelevant retrieval, missing sources, model failures, and malformed structured outputs.
- Integrate a document-question-answering workflow into HADOTA while preserving its existing local chat workflow.
- Document the architecture, evaluation results, known limitations, and how to run the complete local application.

The evaluation will report measured results only. It will not claim broad retrieval or answer quality from a small manually selected sample.

## Current Boundaries

The project currently provides a document knowledge base and a tested semantic retrieval service. The following capabilities are not yet complete:

- Grounded LLM answer generation over retrieved chunks.
- User-facing source citations in generated answers.
- A validated no-answer policy for irrelevant or weak retrieval results.
- Formal retrieval and generation evaluation on a larger labeled dataset.
- Integration of the RAG workflow into the HADOTA web interface.
- Public or cloud deployment.

## Project Principle

Build each stage on validated outputs from the previous stage. Reuse existing ingestion, chunking, embedding, vector-storage, and runtime components instead of rebuilding them unnecessarily. Keep experimental evidence separate from assumptions, and report limitations as clearly as successful results.
