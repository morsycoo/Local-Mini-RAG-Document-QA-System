# Semantic Retrieval

**Project:** Local Mini RAG Document QA System  
**Primary notebook:** `notebooks/04_semantic_retrieval.ipynb`  
**Scope:** Sections 1–14, including implementation, regression tests, real-corpus experiments, persistence integrity, final interpretation, handoff, and technical references.  
**Source:** The completed Markdown sections in the referenced notebook and the test and experiment outputs recorded during this work.

## Contents
- [1. Project Context and Objectives](#1-project-context-and-objectives)
- [2. Existing Infrastructure and Baseline Integrity](#2-existing-infrastructure-and-baseline-integrity)
- [3. Inspecting Existing APIs and Data Contracts](#3-inspecting-existing-apis-and-data-contracts)
- [4. Semantic Retrieval Fundamentals](#4-semantic-retrieval-fundamentals)
- [5. Retrieval Input and Output Contracts](#5-retrieval-input-and-output-contracts)
- [6. Extending the Existing ChromaDB Adapter](#6-extending-the-existing-chromadb-adapter)
- [7. Implementing the Semantic Retrieval Service](#7-implementing-the-semantic-retrieval-service)
- [8. Retrieval Testing and Regression Validation](#8-retrieval-testing-and-regression-validation)
- [9 Real-Corpus Semantic Retrieval Experiments](#9-real-corpus-semantic-retrieval-experiments)
- [10 Retrieval Results Analysis and Interpretation](#10-retrieval-results-analysis-and-interpretation)
- [11 Persistence Integrity and Final Verification](#11-persistence-integrity-and-final-verification)
- [12 Final Results and Interpretation](#12-final-results-and-interpretation)
- [13 Handoff](#13-handoff)
- [14 Technical References](#14-technical-references)

---

# 1. Project Context and Objectives

## 1.1 Project Context

We will focus on implementing the Semantic Retrieval layer of the Local Mini RAG Document QA System.

By the end of embeddings and vector database, the document processing and vector indexing infrastructure had been established:

- 228 document chunks were generated using the Recursive Markdown chunking strategy.
- Each chunk was represented by a 768-dimensional embedding.
- The embedding model is `intfloat/multilingual-e5-base`.
- The model uses `passage: ` as the document embedding prefix.
- Embeddings are normalized and stored as `float32`.
- The embeddings were indexed in a persistent ChromaDB collection.
- The collection name is `hadota_chunks_e5_base_v1`.
- The collection uses cosine distance.

The existing infrastructure provides the foundation for semantic retrieval. However, a query-processing and retrieval layer is still required to allow users to search the indexed knowledge base.

Day 4 will extend the existing architecture without regenerating embeddings or modifying the indexed data.

## 1.2 Problem Definition

The system needs a retrieval component that accepts a natural-language query, converts it into a vector representation using the existing embedding model, and searches the existing ChromaDB collection for semantically relevant document chunks.

Unlike traditional keyword matching, semantic retrieval compares vector representations to identify content with similar meaning, even when the query and document use different wording.

The retrieval component must return ranked results containing the retrieved chunk identifiers, document identifiers, text content, metadata, and similarity distances.

## 1.3 Main Objectives

The primary objectives of semantic retrieval:

1. Validate and normalize user queries without changing their semantic meaning.
2. Prepare queries using the required `query: ` prefix.
3. Generate query embeddings using the existing embedding model and configuration.
4. Validate query embedding dimensions, numerical values, and normalization.
5. Search the existing ChromaDB collection using query embeddings.
6. Retrieve the Top-K most relevant document chunks.
7. Return structured and validated retrieval results.
8. Handle invalid inputs, empty results, and retrieval errors.
9. Test retrieval behavior using English, Arabic, and mixed-language queries.
10. Document experimental observations and retrieval limitations.

## 1.4 Scope and Constraints

### In Scope

- Query validation and preparation.
- Query embedding generation.
- Semantic similarity search.
- ChromaDB collection access and retrieval.
- Top-K result selection.
- Structured retrieval result models.
- Unit and integration testing.
- Multilingual retrieval experiments.
- Retrieval reporting and analysis.

### Out of Scope

- Document ingestion and text extraction.
- Document chunking or chunking strategy changes.
- Embedding regeneration.
- Vector database re-indexing or resetting.
- BM25 and hybrid retrieval.
- Reranking models.
- Query rewriting, multi-query retrieval, and HyDE.
- LLM-based answer generation.
- Production deployment and performance claims.

## 1.5 Architectural Principle

Semantic retrieval is an extension of the existing embeddings infrastructure, not a replacement for it.

The implementation must reuse:

- The existing embedding model and pinned revision.
- The existing embedding configuration.
- The existing query embedding interface.
- The existing ChromaDB persistent storage.
- The existing collection and its cosine distance configuration.

No new embedding model or vector database should be introduced.

The retrieval implementation must not modify, regenerate, or re-index the existing document embeddings.

## 1.6 Expected Outcome

At the end, the system should provide a reusable semantic retrieval interface that accepts a natural-language query and returns up to K ranked document chunks from the existing knowledge base.

Each result should contain:

- `chunk_id`
- `document_id`
- `text`
- `metadata`
- `distance`

The returned distance represents the vector distance reported by the configured retrieval backend. It must not be interpreted as a probability or a calibrated confidence score.

# 2. Existing Infrastructure and Baseline Integrity

## 2.1 Existing Project Infrastructure

The project already contains the main components required for semantic retrieval.

### 2.1.1 Embedding Subsystem

Location: `app/embeddings/`

The existing embedding subsystem provides:

- `EmbeddingConfig`: Defines the embedding model and its configuration.
- `EmbeddingModelManager`: Loads and manages the SentenceTransformer model.
- `EmbeddingEncoder`: Generates and validates embedding vectors.
- `prepare_passage_text`: Prepares document text using the passage prefix.

The subsystem will be reused without introducing another embedding model or manager.

### 2.1.2 Vector Store Subsystem

Location: `app/vector_store/`

The existing vector store subsystem provides:

- `VectorStoreConfig`: Defines persistent storage and collection configuration.
- `ChromaStore`: Manages the persistent ChromaDB client and collection configuration validation.
- `metadata.py`: Maps chunk metadata into ChromaDB-compatible metadata.
- `indexer.py`: Validates and indexes document chunks and embeddings.

The existing collection will be accessed for retrieval without re-indexing or modifying its records.

### 2.1.3 Retrieval Package

Location: `app/retrieval/`

The retrieval package directory already exists, but its implementation files are empty:

- `exceptions.py`
- `models.py`
- `retriever.py`
- `__init__.py`

These files will be implemented as part of Day 4.

## 2.2 Embedding Configuration Baseline

The existing embedding configuration was inspected and verified.

| Parameter | Value |
|---|---|
| Model ID | `intfloat/multilingual-e5-base` |
| Model revision | `ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610` |
| Embedding dimension | 768 |
| Maximum sequence length | 512 |
| Query prefix | `query: ` |
| Passage prefix | `passage: ` |
| Normalize embeddings | True |
| Local files only | True |

The existing `EmbeddingEncoder.encode_text()` method encodes a single text without automatically adding a prefix.

The `encode_texts()` method prepares document passages using `prepare_passage_text()` before batch encoding.

Therefore, query preparation must be handled separately to ensure that the `query: ` prefix is applied exactly once.

## 2.3 Vector Database Baseline

The existing ChromaDB collection was inspected using a persistent client.

| Parameter | Verified Value |
|---|---|
| Database | ChromaDB 1.5.9 |
| Collection | `hadota_chunks_e5_base_v1` |
| Distance metric | Cosine |
| Embedding dimension | 768 |
| Embedding function | `None` |
| HNSW space | Cosine |
| `ef_construction` | 100 |
| `ef_search` | 100 |
| `max_neighbors` | 16 |

The collection uses externally generated embeddings. Therefore, retrieval must use `query_embeddings` rather than `query_texts`.

This preserves the existing embedding pipeline and prevents ChromaDB from introducing a separate embedding function.

## 2.4 Baseline Integrity Verification

The existing processed artifacts and ChromaDB collection were inspected without modifying the stored data.

### 2.4.1 Source Artifacts

| Artifact | Verified Value |
|---|---:|
| Source chunks | 228 |
| Embedding vectors | 228 |
| Embedding dimensions | 768 |
| Embedding data type | `float32` |
| Unique chunk IDs | True |

The loaded embedding matrix had the shape `(228, 768)`.

### 2.4.2 ChromaDB Integrity

| Integrity Check | Result |
|---|---:|
| Collection count | 228 |
| Stored IDs | 228 |
| Expected IDs | 228 |
| Missing IDs | 0 |
| Unexpected IDs | 0 |
| Exact ID match | True |

The stored IDs exactly matched the expected chunk IDs.

Three sample records were also retrieved successfully with their document content and metadata.

The sample inspection confirmed that the collection contains the expected content and metadata structure. However, this content-level inspection covered only three records, not all 228 records.

## 2.5 Environment Baseline

The environment used for Day 4 was inspected.

| Component | Version / Status |
|---|---|
| Python | 3.13.0 |
| PyTorch | 2.12.0+cu130 |
| CUDA availability | True |
| Transformers | 5.19.0 |
| Sentence Transformers | 6.3.0 |
| ChromaDB | 1.5.9 |
| Pydantic | 2.13.4 |

CUDA availability confirms that a CUDA-capable environment is available. It does not establish that previous embedding generation was performed on the GPU.

## 2.6 Implementation Readiness

The inspection identified the following implementation requirements:

1. The existing retrieval package contains empty implementation files.
2. No retrieval-specific tests currently exist.
3. No existing `collection.query()` or `query_embeddings` implementation was found.
4. The Day 4 notebook file exists but is empty.
5. The existing single-text encoding interface can be reused for query embedding generation after query preparation.

The retrieval implementation will build on the existing embedding and vector store components.

## 2.7 Baseline Conclusion

The baseline integrity checks confirmed:

- 228 source chunks are available.
- 228 corresponding embedding vectors are available.
- The embedding matrix has 768 dimensions and uses `float32`.
- The ChromaDB collection contains 228 records.
- All expected chunk IDs are present.
- No missing or unexpected IDs were detected.
- The collection configuration matches the expected embedding and distance settings.

These checks establish structural and identifier consistency before retrieval implementation.

They do not establish semantic retrieval quality, ranking accuracy, or retrieval performance. Those properties will be investigated through the experiments conducted.

# 3. Inspecting Existing APIs and Data Contracts

## 3.1 Embedding Subsystem Interfaces

The existing embedding subsystem is implemented in `app/embeddings/`.

Its main components are:

- `EmbeddingConfig`
- `EmbeddingModelManager`
- `EmbeddingEncoder`
- Text preparation utilities

These components will be reused by the retrieval implementation.

### 3.1.1 EmbeddingConfig

`EmbeddingConfig` provides the shared configuration for the embedding subsystem.

Relevant attributes include:

- `model_id`
- `revision`
- `embedding_dimension`
- `max_sequence_length`
- `query_prefix`
- `passage_prefix`
- `normalize_embeddings`
- `local_files_only`
- `device`

The retrieval implementation will use the existing configuration rather than duplicating model settings.

### 3.1.2 EmbeddingModelManager

`EmbeddingModelManager` manages the embedding model lifecycle.

Its public interface includes:

| Interface | Responsibility |
|---|---|
| `load()` | Load the configured model or return the existing loaded instance |
| `get_model()` | Return the loaded model |
| `unload()` | Release the manager's model reference |
| `selected_device` | Return the selected device after model loading |

The manager caches the loaded model instance. This behavior allows the retrieval component to reuse the existing model without introducing another model lifecycle manager.

### 3.1.3 EmbeddingEncoder

The existing `EmbeddingEncoder` exposes two encoding methods.

**Single-text encoding:**

`encode_text(text: str) -> np.ndarray`

- Accepts one text string.
- Does not automatically add a query or passage prefix.
- Uses the configured normalization behavior.
- Converts the result to `float32`.
- Validates the expected embedding shape.
- Rejects non-finite values.

**Batch passage encoding:**

`encode_texts(texts: Sequence[str]) -> np.ndarray`

- Accepts a sequence of texts.
- Prepares each text using `prepare_passage_text()`.
- Adds the configured passage prefix when needed.
- Returns a validated embedding matrix.

The retrieval component will use `encode_text()` for individual queries.

### 3.1.4 Query Text Preparation

The existing text preparation module provides:

`prepare_passage_text(text, config)`

It validates the input and applies the configured passage prefix without duplicating it.

However, a corresponding query preparation function does not currently exist.

A new function, `prepare_query_text(text, config)`, will be introduced to:

- Validate query input.
- Reject empty or whitespace-only queries.
- Apply the configured query prefix.
- Avoid duplicate query prefixes.
- Preserve the original query content apart from trimming surrounding whitespace.

This keeps query preparation separate from document passage preparation.

## 3.2 Vector Store Interfaces

The existing vector store is implemented in `app/vector_store/`.

The `ChromaStore` class provides:

- `connect()`
- `_expected_collection_metadata()`
- `_validate_collection()`
- `get_or_create_collection()`
- `client` property
- `collection` property

### 3.2.1 Existing Collection Creation Behavior

The existing `get_or_create_collection()` method calls ChromaDB's `get_or_create_collection()` interface.

This method is appropriate for indexing workflows, where collection creation is allowed.

It is not appropriate as the retrieval initialization method because retrieval must not create a new collection when the expected collection is missing.

A dedicated existing-collection loading method will therefore be added using ChromaDB's `get_collection()` interface.

The new method must:

1. Establish the persistent client connection.
2. Load the configured collection without creating it.
3. Validate the collection configuration.
4. Store the loaded collection reference in `self._collection`.
5. Return the validated collection.

The retrieval workflow must not call indexing or upsert operations.

Note: The existing `connect()` implementation creates the persistence directory with `mkdir(..., exist_ok=True)`. The directory already exists in the current project baseline. Collection loading itself will use the existing collection and will not create or modify vector records.

### 3.2.2 ChromaDB Query Interface

The retrieval component will submit externally generated query embeddings to ChromaDB.

The expected query interface is:

```python
collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=top_k,
    include=[
        "documents",
        "metadatas",
        "distances",
    ],
)
```

The use of `query_embeddings` is required because the existing collection was created with `embedding_function=None`.

The query result contains nested lists because ChromaDB supports multiple queries in one request.

For a single query, the corresponding result fields are accessed using index zero:

```python
results["ids"][0]
results["documents"][0]
results["metadatas"][0]
results["distances"][0]
```

The positional alignment between these fields must be preserved when constructing retrieval results.

## 3.3 Existing Data Contracts

### 3.3.1 ChunkRecord

The existing `ChunkRecord` model is defined in `app/chunking/models.py`.

Its fields include:

- `chunk_id`
- `document_id`
- `page_number`
- `chunk_index`
- `content`
- `char_start`
- `char_end`
- `content_hash`
- `section_path`
- `strategy`
- `config_signature`
- `chunking_version`
- `metadata`

This model represents a processed source chunk. It is not a retrieval result model and will not be reused as one.

### 3.3.2 Stored ChromaDB Metadata

The existing `map_chunk_metadata()` function defines the metadata stored with each indexed chunk.

The mapped fields include:

- `document_id`
- `file_name`
- `source_path`
- `file_type`
- `block_type`
- `page_number`
- `chunk_index`
- `char_start`
- `char_end`
- `section_path`
- `strategy`
- `config_signature`
- `chunking_version`
- `content_hash`
- `chunk_size_chars`
- `min_chunk_size_chars`
- `embedding_model`
- `embedding_revision`
- `embedding_dimension`

Two implementation details are important:

1. `section_path` is serialized as a JSON string before being stored in ChromaDB.
2. `chunk_id` is stored as the ChromaDB record ID rather than as a metadata field.

Therefore, retrieval results must obtain their fields from the corresponding ChromaDB response arrays:

| Retrieval Field | ChromaDB Response Field |
|---|---|
| `chunk_id` | `ids` |
| `document_id` | `metadatas` |
| `text` | `documents` |
| `metadata` | `metadatas` |
| `distance` | `distances` |

## 3.4 Proposed Retrieval Result Contract

A new Pydantic model named `RetrievalResult` will represent one retrieved chunk.

Its initial contract is:

| Field | Type | Description |
|---|---|---|
| `chunk_id` | `str` | Unique chunk identifier |
| `document_id` | `str` | Parent document identifier |
| `text` | `str` | Retrieved chunk content |
| `metadata` | `dict` | Stored chunk metadata |
| `distance` | `float` | Distance returned by ChromaDB |

The result model will validate the required fields and reject invalid values.

The distance value will retain the meaning provided by ChromaDB. It will not be converted into a probability or confidence score.

## 3.5 Exception Boundaries

The project already defines separate exception hierarchies for embeddings and vector storage.

The retrieval subsystem will define its own exceptions in `app/retrieval/exceptions.py`.

The retrieval exception boundary should distinguish:

- Invalid query input.
- Invalid retrieval parameters.
- Query embedding validation failures.
- Retrieval execution failures.
- Invalid or inconsistent ChromaDB query responses.

Existing embedding and vector store exceptions should be reused where appropriate rather than duplicated.

When translating lower-level errors into retrieval-level errors, the original exception should be preserved through exception chaining.

## 3.6 API Inspection Conclusion

The existing code provides reusable model management, text encoding, configuration, collection validation, and metadata mapping interfaces.

The main missing capabilities are:

1. Query-specific text preparation.
2. Safe loading of an existing ChromaDB collection without creating it.
3. The retrieval query execution layer.
4. Structured retrieval result models.
5. Retrieval-specific exception handling and tests.

The implementation will extend these existing interfaces while preserving the current embedding configuration, collection, and indexed records.

# 4. Semantic Retrieval Fundamentals

## 4.1 Dense Embeddings and Semantic Representation

A dense embedding is a numerical vector representation of an input text.

Instead of comparing queries and documents only through exact word matching, an embedding model maps each text into a continuous vector space.

In this project, the `intfloat/multilingual-e5-base` model represents each input using a 768-dimensional vector.

For example:

```text
Input:
How does a local LLM manage memory?

Embedding:
[0.021, -0.034, 0.018, ..., 0.012]
```

The resulting vector represents the input text as a whole rather than assigning one independent vector to each word.

Texts with related semantic content are expected to have relatively similar vector representations.

For example, the following queries may have semantic overlap despite using different words:

- How does an LLM manage memory?
- What techniques reduce memory consumption during inference?

Semantic similarity is model-dependent. It is not a guarantee that every pair of semantically related texts will receive nearby vectors.

## 4.2 Query Passage Asymmetry in E5

The E5 model uses different prefixes depending on the role of the input text.

| Input Role | Prefix | Example |
|---|---|---|
| Query | `query: ` | `query: How does KV cache work?` |
| Passage | `passage: ` | `passage: KV cache stores previously computed attention keys and values...` |

The existing Day 3 pipeline used `passage: ` when generating document embeddings.

Day 4 must use `query: ` when generating user query embeddings.

These prefixes are part of the model's intended input format. Omitting them can degrade retrieval performance.

The expected query processing flow is:

```text
User Query
    |
    v
Query Preparation
    |
    v
"query: " + query
    |
    v
EmbeddingEncoder.encode_text()
    |
    v
768-dimensional Query Vector
```

The query prefix must be applied exactly once.

## 4.3 Cosine Similarity

After generating the query embedding, the retrieval system compares it with the stored document embeddings.

Cosine similarity measures the cosine of the angle between two vectors.

Its mathematical definition is:

$$
operatorname{cosine_similarity}(q,d)
=
frac{q cdot d}
{|q|_2 |d|_2}
$$

Where:

- $(q)$ is the query embedding.
- $(d)$ is a document embedding.
- $(q \cdot d)$ is the dot product.
- $(|q|_2)$ and $(|d|_2)$ are their L2 norms.

Cosine similarity measures directional alignment rather than the absolute vector magnitudes.

### 4.3.1 L2 Normalization

The existing embedding configuration enables normalization:

```python
normalize_embeddings = True
```

L2 normalization scales each non-zero vector to have a norm approximately equal to one:

$$
\|v\|_2 \approx 1
$$

For normalized query and document embeddings, cosine similarity simplifies to:

$$
\operatorname{cosine\_similarity}(q,d)
\approx q \cdot d
$$

This makes the dot product equivalent to cosine similarity, subject to numerical precision.

### 4.3.2 Cosine Similarity vs. Cosine Distance

Cosine similarity and cosine distance express related but different quantities.

- Higher cosine similarity indicates greater directional similarity.
- Lower cosine distance indicates closer vectors.

For the cosine distance convention used by ChromaDB:

$$
\operatorname{cosine\_distance}(q,d)
=
1-\operatorname{cosine\_similarity}(q,d)
$$

Illustrative values:

| Cosine Similarity | Cosine Distance |
|---:|---:|
| 0.95 | 0.05 |
| 0.80 | 0.20 |
| 0.60 | 0.40 |
| 0.30 | 0.70 |

Therefore, retrieval results should be ordered by ascending cosine distance.

A distance value is not a probability, a calibrated confidence score, or a direct measure of answer correctness.

## 4.4 Top K Nearest Neighbor Search

Top-K retrieval selects up to K nearest document vectors for a given query vector.

For example:

```python
top_k = 5
```

The retrieval system requests the five nearest chunks from the ChromaDB collection.

An illustrative result set is:

| Rank | Chunk | Cosine Distance |
|---:|---|---:|
| 1 | Chunk A | 0.08 |
| 2 | Chunk B | 0.13 |
| 3 | Chunk C | 0.19 |
| 4 | Chunk D | 0.24 |
| 5 | Chunk E | 0.31 |

The results are ordered from the smallest distance to the largest distance.

### 4.4.1 Effect of K

The value of K controls the maximum number of retrieved chunks.

- A very small K may omit useful information.
- A larger K may retrieve additional context, including less relevant chunks.
- The appropriate value depends on the query, corpus, and downstream application.

The following values will be evaluated in Day 4:

$$
K \in \{1,3,5,10\}
$$

If K exceeds the number of available matching records, ChromaDB returns only the available results.

### 4.4.2 Top-K Does Not Guarantee Relevance

Top-K retrieval ranks results relative to the query and the available collection.

It does not guarantee that every returned chunk is relevant.

For example, a result set may contain:

- One highly relevant chunk.
- Two partially relevant chunks.
- Two unrelated chunks.

Therefore, retrieval quality must be evaluated separately from the number of returned results.

The current collection uses an HNSW index. Its nearest-neighbor search should not be assumed to be identical to exhaustive exact search without a dedicated comparison.

## 4.5 End-to-End Retrieval Process

The semantic retrieval pipeline combines query preparation, embedding generation, vector search, and result mapping.

```text
1. User Query
       |
       v
2. Query Preparation
   - Validate input
   - Trim surrounding whitespace
   - Add "query: " prefix
       |
       v
3. Query Encoding
   - Existing E5 model
   - 768-dimensional vector
   - L2 normalization
       |
       v
4. ChromaDB Vector Search
   - Existing collection
   - External query embedding
   - Cosine distance
       |
       v
5. Top-K Selection
   - Nearest chunks
   - Ascending distance order
       |
       v
6. Structured Retrieval Results
   - chunk_id
   - document_id
   - text
   - metadata
   - distance
```

## 4.6 Key Takeaways

1. Embeddings represent complete text inputs as dense numerical vectors.
2. E5 uses `query: ` and `passage: ` prefixes for their respective input roles.
3. L2 normalization makes cosine similarity equivalent to the dot product for normalized vectors.
4. ChromaDB returns cosine distance for a collection configured with cosine space.
5. Lower cosine distance indicates a closer vector match.
6. Top-K controls the maximum number of returned results, not their relevance.
7. Retrieval quality requires evaluation beyond simply checking whether the query executes successfully.

# 5. Retrieval Input and Output Contracts

## 5.1 Query Input Contract

The retrieval service accepts a user query and a requested number of results (`top_k`).

Query validation rules:

- Reject non-string inputs.
- Reject empty and whitespace-only strings.
- Trim leading and trailing whitespace.
- Preserve Arabic, English, and mixed-language text.
- Preserve punctuation, casing, and internal whitespace.
- Do not perform translation, stemming, lowercasing, stop-word removal, or query rewriting.

The `top_k` parameter must be an integer in the range `[1, 20]`. Boolean values and floating-point values must be rejected explicitly.

## 5.2 Query Embedding Contract

The query must use the existing `intfloat/multilingual-e5-base` model and its configured revision.

The query prefix is `query: ` and must be applied exactly once.

The resulting embedding must satisfy the following conditions:

- Shape: `(768,)`
- Data type: `float32`
- All values must be finite.
- The vector must be non-zero.
- The L2 norm must be approximately equal to 1.

The existing embedding encoder and model configuration must be reused.

## 5.3 Retrieval Result Contract

Each retrieved result contains:

- `chunk_id`: Unique chunk identifier.
- `document_id`: Source document identifier.
- `text`: Retrieved chunk content.
- `metadata`: Original ChromaDB metadata.
- `distance`: Cosine distance returned by ChromaDB.

The original distance value must be preserved. It must not be interpreted as a probability or confidence score.

## 5.4 ChromaDB Response Mapping

The existing ChromaDB collection is queried using `query_embeddings`, because its embedding function is disabled.

The query response contains nested result lists. For a single query, the first outer element is used.

IDs, documents, metadata, and distances must remain aligned by index. The original ranking returned by ChromaDB must be preserved.

Malformed responses with inconsistent result lengths must be rejected.

## 5.5 Empty and Partial Results

The retrieval service may return fewer results than requested when fewer matches are available.

An empty result list is a valid outcome and must not be treated as an exception.

## 5.6 Retrieval Boundaries

Performs semantic retrieval only.

It does not:

- Re-ingest or re-chunk documents.
- Generate new document embeddings.
- Modify or rebuild the existing ChromaDB collection.
- Perform answer generation.
- Apply reranking, hybrid search, or query rewriting.

The retrieval operation must be read-only with respect to the indexed corpus.

# 6. Extending the Existing ChromaDB Adapter

## 6.1 Existing Collection Loading

The existing `ChromaStore` adapter was extended with `load_existing_collection()`.

The method uses `client.get_collection()` instead of `get_or_create_collection()` to ensure that retrieval only loads an existing collection and never creates a new one.

The loaded collection is validated against the existing embedding configuration:

- Embedding model.
- Model revision.
- Embedding dimension.
- Distance metric.
- HNSW distance space.

The validated collection is assigned to the adapter's internal collection state.

## 6.2 Vector Search Operation

The adapter was extended with `query_by_embedding()`.

The method accepts a precomputed query embedding and a requested result count (`top_k`).

It performs the search using:

- `query_embeddings` rather than `query_texts`.
- The requested `top_k` as ChromaDB's `n_results`.
- Documents, metadata, and distances as requested result fields.

The adapter does not perform query encoding, prefix preparation, result ranking, or result transformation.

## 6.3 Integration Testing

A real ChromaDB integration test was added using a temporary collection and three synthetic vectors.

The test verified:

- Query execution with precomputed embeddings.
- Exact-match ranking.
- Similarity-based ordering.
- Document and metadata alignment.
- Cosine distance ordering.

The test uses synthetic vectors and validates adapter behavior, not the semantic quality of the E5 model.

## 6.4 Test Results

The focused ChromaDB test suite completed with:

- 26 passed.
- 0 failed.
- 11 ChromaDB deprecation warnings.

The existing persistent project collection was not modified by the integration test.

# 7. Implementing the Semantic Retrieval Service

## 7.1 Retrieval Service Architecture

The Semantic Retrieval Service is the orchestration layer responsible for connecting the existing embedding subsystem with the existing ChromaDB vector store.

Its primary responsibility is to transform a validated user query into a ranked list of structured retrieval results.

The service coordinates the following operations:

1. Validate the incoming query and the requested number of results (`top_k`).
2. Prepare the query using the configured E5 query prefix.
3. Generate the query embedding using the existing embedding encoder.
4. Validate the generated embedding.
5. Execute vector search against the existing persistent ChromaDB collection.
6. Convert the raw ChromaDB response into validated `RetrievalResult` objects.
7. Preserve the original ranking, document identifiers, chunk content, and metadata.
8. Normalize and propagate retrieval-related failures through the existing exception handling design.

### 7.1.1 Retrieval Pipeline

The implemented architecture follows this execution flow:

```text
                    User Query + Top-K
                            |
                            v
                 RetrievalService.retrieve()
                            |
                            v
                    Query Validation
                            |
                            v
                   Query Preparation
                    "query: " prefix
                            |
                            v
                   Query Embedding
                EmbeddingEncoder.encode_text()
                            |
                            v
                Query Embedding Validation
                 - Shape: (768,)
                 - dtype: float32
                 - Finite values
                 - Non-zero vector
                 - L2 normalization
                            |
                            v
                 ChromaStore.query_by_embedding()
                            |
                            v
                Existing Persistent Collection
                            |
                            v
                    Top-K Vector Search
                     Cosine Distance
                            |
                            v
                  Raw ChromaDB Response
                            |
                            v
                     Result Mapping
                            |
                            v
                  RetrievalResult Validation
                            |
                            v
                 Ranked Retrieval Results
                            |
                            v
                   List[RetrievalResult]
```

### 7.1.2 Separation of Responsibilities

The implementation maintains clear boundaries between the existing components.

| Component | Responsibility |
|---|---|
| `EmbeddingConfig` | Provides the shared embedding configuration |
| `EmbeddingModelManager` | Manages the embedding model lifecycle |
| `EmbeddingEncoder` | Generates query embeddings |
| Query preparation utilities | Validate and prepare query text |
| `ChromaStore` | Manages persistent collection access and vector search |
| `RetrievalService` | Coordinates the retrieval workflow |
| `RetrievalResult` | Represents a validated retrieved chunk |

The retrieval service does not directly manage ChromaDB clients, initialize a separate embedding model, or modify indexed records.

This separation keeps the retrieval layer independent of the internal implementation details of the embedding and storage subsystems.

## 7.2 Dependency Injection and Component Reuse

The retrieval service uses dependency injection to receive its existing dependencies.

Instead of creating new instances of the embedding model or vector database internally, it receives the required components through its constructor.

The main dependencies are:

- An existing `EmbeddingEncoder` instance.
- An existing `ChromaStore` instance.
- The shared `EmbeddingConfig`.

### 7.2.1 Embedding Component Reuse

The existing embedding model is managed by `EmbeddingModelManager`.

The retrieval service uses the existing encoder, which already provides the functionality required to generate individual text embeddings.

No second `SentenceTransformer` instance is introduced.

This avoids duplicating model initialization and ensures that query embeddings use the same configured model and revision as the stored passage embeddings.

### 7.2.2 Vector Store Reuse

The retrieval service receives the existing `ChromaStore` adapter.

The adapter remains responsible for:

- Establishing the persistent ChromaDB connection.
- Loading the existing collection.
- Validating collection configuration.
- Executing vector search.

The retrieval service does not create another ChromaDB client or access the collection through a separate persistence implementation.

### 7.2.3 Dependency Injection Benefits

The selected architecture provides several engineering benefits:

1. **Testability:** Dependencies can be replaced with controlled test doubles.
2. **Reusability:** Existing embedding and storage components are reused.
3. **Separation of concerns:** The retrieval service focuses on orchestration.
4. **Consistency:** Query encoding and stored passage embeddings use the same model configuration.
5. **Maintainability:** Changes to storage initialization remain isolated within the vector store adapter.

The implementation also avoids loading the persistent collection repeatedly during normal retrieval operations.

Collection loading is cached by the adapter after successful initialization. If loading fails, a subsequent attempt can retry rather than permanently retaining a failed initialization state.

## 7.3 Query Validation and Preparation

Before generating an embedding, the retrieval service validates the incoming query.

This stage ensures that invalid input is rejected before any embedding or database operation takes place.

### 7.3.1 Query Validation Rules

The query must satisfy the following requirements:

| Condition | Expected Behavior |
|---|---|
| String input | Accepted |
| Empty string | Rejected |
| Whitespace-only string | Rejected |
| Non-string input | Rejected |
| Leading whitespace | Removed |
| Trailing whitespace | Removed |
| Internal whitespace | Preserved |
| Arabic text | Preserved |
| English text | Preserved |
| Mixed-language text | Preserved |
| Punctuation | Preserved |
| Original casing | Preserved |

The validation process does not perform:

- Translation.
- Lowercasing.
- Stemming.
- Stop-word removal.
- Punctuation removal.
- Query rewriting.

The purpose is to validate the query without changing its semantic content.

### 7.3.2 Top-K Validation

The retrieval service accepts a configurable `top_k` parameter.

The supported range is:

$$
1 \leq top\_k \leq 20
$$

The following conditions are enforced:

- `top_k` must be an integer.
- Values below 1 are rejected.
- Values above 20 are rejected.
- Boolean values are rejected explicitly.
- Floating-point values are rejected.

The default retrieval value is:

```python
top_k = 5
```

This allows callers to request different result counts while keeping the retrieval boundary controlled.

### 7.3.3 Query Prefix Preparation

The project uses the multilingual E5 embedding model.

The model expects different prefixes for query and passage inputs:

| Input Type | Prefix |
|---|---|
| Query | `query: ` |
| Passage | `passage: ` |

The existing document embeddings were generated using the passage prefix.

Therefore, query preparation must use the query prefix.

The preparation process ensures that:

1. The query is a valid string.
2. Surrounding whitespace is removed.
3. The configured query prefix is applied.
4. An existing query prefix is not duplicated.
5. The original query content is preserved.

The expected transformation is:

```text
Original Query:
How does KV cache work?

Prepared Query:
query: How does KV cache work?
```

The prefix is applied exactly once.

The query preparation operation does not modify the stored document embeddings or their passage prefixes.

## 7.4 Generate the Query Embedding

After successful validation and preparation, the retrieval service generates a numerical representation of the query.

The existing `EmbeddingEncoder` is reused for this operation.

### 7.4.1 Encoder Reuse

The implementation uses the existing single-text encoding interface:

```python
EmbeddingEncoder.encode_text()
```

This method receives the prepared query and generates its embedding using the already configured model.

The encoder is responsible for:

- Running the embedding model.
- Applying the configured normalization behavior.
- Converting the output into the expected numerical representation.
- Validating the generated embedding structure.

The retrieval service does not instantiate another embedding model or duplicate the encoding implementation.

### 7.4.2 Embedding Configuration

The query encoder uses the same model configuration established during Day 3.

| Parameter | Value |
|---|---|
| Model | `intfloat/multilingual-e5-base` |
| Model revision | `ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610` |
| Embedding dimension | 768 |
| Data type | `float32` |
| Normalization | L2 normalization |
| Query prefix | `query: ` |
| Passage prefix | `passage: ` |

Using the same model revision is important because query and passage vectors must be generated within a compatible embedding space.

### 7.4.3 Query Embedding Output

The encoder returns a single numerical vector.

Its expected shape is:

```python
(768,)
```

The vector is subsequently passed to the embedding integrity validation stage before it reaches ChromaDB.

The query embedding is generated dynamically for each retrieval request. It is not stored as a new document embedding and does not trigger document indexing.

## 7.5 Validate Query Embedding Integrity

A successful encoder call does not automatically guarantee that its output is suitable for vector search.

The retrieval service therefore validates the generated query embedding before submitting it to ChromaDB.

### 7.5.1 Embedding Validation Requirements

The query vector must satisfy the following conditions:

| Validation | Expected Value |
|---|---|
| Shape | `(768,)` |
| Data type | `float32` |
| Finite values | All values must be finite |
| Zero vector | Rejected |
| L2 norm | Approximately 1 |
| Dimensional consistency | Must match the configured embedding dimension |

### 7.5.2 Shape Validation

The vector must contain exactly 768 dimensions.

An unexpected number of dimensions indicates an incompatible embedding output and must be rejected.

### 7.5.3 Data Type Validation

The expected numerical representation is:

```python
numpy.float32
```

This maintains consistency with the existing stored embedding matrix.

### 7.5.4 Finite Value Validation

All vector elements must contain finite numerical values.

The validation rejects embeddings containing:

- `NaN`
- Positive infinity
- Negative infinity

These values would make similarity calculations unreliable.

### 7.5.5 Zero Vector Validation

A zero vector is not a valid normalized semantic representation.

It must be rejected before similarity search.

### 7.5.6 L2 Normalization Validation

The query vector must have an L2 norm approximately equal to one.

The mathematical condition is:

$$
\|q\|_2 \approx 1
$$

A numerical tolerance is necessary because floating-point operations may introduce small precision differences.

### 7.5.7 Validation Outcome

Only embeddings satisfying the complete integrity contract are allowed to proceed to vector search.

Invalid embeddings are rejected before the ChromaDB query operation.

This prevents malformed numerical representations from reaching the vector database.

## 7.6 Execute Top-K Vector Search

After query embedding validation, the retrieval service executes the vector search through the existing `ChromaStore` adapter.

The adapter uses the persistent collection established during the previous implementation stage.

### 7.6.1 Existing Collection Loading

The retrieval service uses the existing collection-loading method:

```python
load_existing_collection()
```

This method loads the configured collection using ChromaDB's existing-collection access interface.

It does not create a new collection.

Before using the collection, its configuration is validated against the expected embedding configuration.

The retrieval workflow therefore reuses the existing persistent collection:

```text
Persistent ChromaDB
        |
        v
hadota_chunks_e5_base_v1
        |
        v
Existing 228 Indexed Records
```

### 7.6.2 Vector Search Operation

The adapter executes the search through:

```python
query_by_embedding()
```

The method accepts:

- A precomputed query embedding.
- The requested number of results (`top_k`).

The underlying ChromaDB operation uses:

```python
collection.query(
    query_embeddings=[query_embedding.tolist()],
    n_results=top_k,
    include=[
        "documents",
        "metadatas",
        "distances",
    ],
)
```

The adapter converts the NumPy-based embedding representation into a Python-compatible list before passing it to ChromaDB.

This conversion ensures that the embedding values are represented as standard Python floating-point values at the database boundary.

### 7.6.3 Why query_embeddings Is Used

The existing collection was created with:

```python
embedding_function=None
```

Therefore, ChromaDB does not generate query embeddings automatically.

The embedding model is managed externally by the project.

Consequently, the retrieval operation must use:

```python
query_embeddings
```

rather than:

```python
query_texts
```

This preserves the existing embedding architecture and prevents ChromaDB from introducing a separate embedding function.

### 7.6.4 Requested Result Fields

The adapter requests three result fields:

| Field | Purpose |
|---|---|
| `documents` | Retrieved chunk content |
| `metadatas` | Original source and chunk metadata |
| `distances` | Cosine distance associated with each result |

The record identifiers are also returned by ChromaDB and are used to preserve chunk identity.

### 7.6.5 Ranking Behavior

The existing collection uses cosine distance.

For cosine distance:

$$
d(q,x)=1-\operatorname{cosine\_similarity}(q,x)
$$

A lower distance indicates greater directional similarity between the query and the retrieved embedding.

ChromaDB returns the nearest results in ranking order.

The retrieval adapter preserves this order rather than independently sorting or recalculating the distances.

The distance value is retained exactly as returned by ChromaDB.

It is not interpreted as:

- A probability.
- A confidence score.
- A calibrated relevance value.
- A guarantee of answer correctness.

### 7.6.6 Empty Search Results

A valid query may return no matching records.

The retrieval service supports this condition and returns an empty result list.

An empty search result is not treated as an infrastructure failure.

## 7.7 Convert Results into Validated Retrieval Objects

ChromaDB returns its query response as a dictionary containing nested result lists.

The retrieval service converts this raw response into the project's structured retrieval contract.

### 7.7.1 ChromaDB Response Structure

For a single query, the response contains fields similar to:

```python
{
    "ids": [
        ["chunk_001", "chunk_002"]
    ],
    "documents": [
        ["First retrieved chunk", "Second retrieved chunk"]
    ],
    "metadatas": [
        [
            {"document_id": "doc_001"},
            {"document_id": "doc_002"}
        ]
    ],
    "distances": [
        [0.08, 0.15]
    ]
}
```

The outer list represents the query dimension.

Since the retrieval service submits one query at a time, the corresponding results are accessed from the first outer element.

### 7.7.2 RetrievalResult Model

The project uses the existing retrieval result contract:

```python
RetrievalResult
```

Each result contains:

| Field | Description |
|---|---|
| `chunk_id` | Unique identifier of the retrieved chunk |
| `document_id` | Identifier of the source document |
| `text` | Retrieved chunk content |
| `metadata` | Original ChromaDB metadata |
| `distance` | Distance returned by ChromaDB |

The model provides a consistent representation of retrieved information independently of the underlying ChromaDB response structure.

### 7.7.3 Response Mapping

The mapping operation associates each result position with its corresponding values:

```text
ChromaDB Response
       |
       v
IDs + Documents + Metadata + Distances
       |
       v
Position-Based Mapping
       |
       v
RetrievalResult Objects
       |
       v
List[RetrievalResult]
```

The mapping operation must ensure that:

1. Each chunk identifier corresponds to its original document content.
2. Each document identifier is associated with the correct metadata.
3. Each distance belongs to the corresponding retrieved chunk.
4. The original result ordering is preserved.
5. Malformed responses are rejected.
6. Empty responses are accepted.

### 7.7.4 Model Validation

Each mapped object is validated using the existing `RetrievalResult` model.

The model enforces the defined result structure and rejects unexpected fields.

It is also immutable, preventing accidental modification of an already constructed retrieval result.

This creates a clear boundary between the raw database response and the structured output of the retrieval service.

## 7.8 Preserve Source Metadata and Ranking

Retrieval results must preserve their relationship with the original indexed chunks.

Returning text alone is insufficient because downstream components need to identify where the retrieved information originated.

### 7.8.1 Source Traceability

The original metadata is preserved inside each `RetrievalResult`.

Relevant metadata fields include:

- `document_id`
- `file_name`
- `source_path`
- `file_type`
- `page_number`
- `chunk_index`
- `char_start`
- `char_end`
- `section_path`
- `strategy`
- `config_signature`
- `chunking_version`
- `content_hash`
- `embedding_model`
- `embedding_revision`
- `embedding_dimension`

The retrieval service does not invent metadata values or reconstruct missing source information.

It preserves the metadata returned by the existing vector store.

### 7.8.2 Ranking Preservation

The original ChromaDB ranking is maintained during result mapping.

For example:

| Rank | Chunk | Distance |
|---:|---|---:|
| 1 | Chunk A | 0.08 |
| 2 | Chunk B | 0.14 |
| 3 | Chunk C | 0.21 |

The retrieval service must not reorder these results during conversion.

The distance associated with each chunk must remain aligned with its identifier, content, and metadata.

### 7.8.3 Metadata Alignment

A critical requirement is preserving the positional relationship between:

```text
ID[i]
Document[i]
Metadata[i]
Distance[i]
```

All four values must describe the same retrieved record.

A mapping error could otherwise associate the correct text with the wrong source document or distance.

The implementation includes dedicated tests to verify metadata preservation and ranking consistency.

### 7.8.4 Downstream Source Attribution

The metadata preserved by the retrieval service provides the information required for future source attribution.

The next stage can use this information to associate generated answers with their supporting documents and sections.

However, source metadata alone does not establish that a retrieved chunk is relevant or that a generated answer is correct.

Those properties require separate evaluation.

## 7.9 Handle Retrieval and Infrastructure Failures

The retrieval service must distinguish invalid user input, invalid embedding output, malformed database responses, and infrastructure failures.

These conditions are handled at their respective component boundaries.

### 7.9.1 Query Validation Failures

Invalid queries and invalid `top_k` values are rejected before encoding.

This prevents unnecessary model execution and database operations.

### 7.9.2 Embedding Generation Failures

Failures originating from the embedding encoder are handled by the retrieval service's exception handling mechanism.

An unsuccessful encoding operation must not proceed to vector search.

### 7.9.3 Embedding Integrity Failures

Embeddings that violate the expected shape, data type, finite-value, non-zero, or normalization requirements are rejected before reaching ChromaDB.

### 7.9.4 Collection Loading Failures

The retrieval service relies on the existing collection-loading mechanism.

If collection initialization fails, the error is handled through the vector store and retrieval exception boundaries.

A failed collection-loading attempt does not permanently prevent a subsequent retry.

### 7.9.5 Vector Search Failures

Errors raised during the ChromaDB query operation are handled by the storage adapter and propagated through the retrieval service's exception handling design.

The retrieval service does not silently convert database failures into successful empty retrieval results.

### 7.9.6 Malformed ChromaDB Responses

The mapping stage validates the response structure before creating retrieval objects.

Malformed responses, missing required result fields, or inconsistent result lengths are rejected.

This prevents incomplete or misaligned retrieval objects from being returned.

### 7.9.7 Empty Results vs. Errors

The implementation distinguishes two different situations:

| Condition | Expected Behavior |
|---|---|
| Valid query with no matching records | Return an empty list |
| Invalid query | Reject the input |
| Invalid embedding | Reject the embedding |
| Malformed database response | Raise a mapping-related failure |
| Collection loading failure | Handle as a storage failure |
| ChromaDB query failure | Handle as a retrieval infrastructure failure |

This distinction is important because the absence of relevant records is a valid retrieval outcome, while an unsuccessful database operation is an execution failure.

### 7.9.8 Failure Handling Tests

The retrieval implementation includes tests covering:

- Invalid query values.
- Invalid `top_k` values.
- Encoder failures.
- Invalid query embeddings.
- Collection loading failures.
- ChromaDB query failures.
- Malformed responses.
- Empty retrieval results.
- Collection loading retries.

These tests verify that failures are handled at the appropriate boundaries without producing misleading retrieval results.

## 7.10 First End-to-End Retrieval Execution

After implementing the retrieval components and validating their individual contracts, the complete retrieval pipeline was executed against the existing persistent ChromaDB collection.

This stage verifies the integration of the embedding model, query encoder, vector store adapter, and retrieval service using the actual project corpus.

### 7.10.1 Retrieval Configuration

The first end-to-end execution used the following configuration:

| Parameter | Actual Value |
|---|---|
| Embedding model | `intfloat/multilingual-e5-base` |
| Model revision | `ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610` |
| Embedding dimension | 768 |
| Selected device | `cuda:0` |
| Vector database | ChromaDB |
| Collection | `hadota_chunks_e5_base_v1` |
| Distance metric | Cosine |
| Initial query Top-K | 5 |
| Existing indexed records | 228 |

The model loaded successfully on the CUDA device.

The retrieval service generated a query embedding and executed the search against the existing persistent collection.

No document re-embedding or re-indexing operation was performed.

### 7.10.2 Initial End-to-End Retrieval Execution

The first query was:

**Query:**

```text
Which embedding model and embedding dimension does the project use?
```

The execution returned five ranked results.

The first retrieved result was:

| Field | Actual Result |
|---|---|
| Rank | 1 |
| Source | `README_04_prompt_construction_and_structured_output.md` |
| Section | `Project` |
| Distance | `0.201503` |
| Chunk ID | `ad23d0865e4495bcbc985fe5e12f7d7c7f64dace6a844bc6e56adea3316f0728` |
| Document ID | `4bc29707830b7f97` |

The retrieved content contained project information, but it did not directly answer the question about the embedding model and embedding dimension.

This demonstrated an important distinction:

A successful vector search does not automatically guarantee that the first retrieved chunk contains the exact information requested.

The execution confirmed that the complete retrieval pipeline was operational, while the relevance of individual results still required evaluation.

### 7.10.3 First Execution Outcome

The initial execution confirmed:

- The embedding model loaded successfully.
- The configured model revision was available.
- The query embedding was generated.
- The persistent ChromaDB collection was accessible.
- The vector search returned the requested number of results.
- Ranked results were produced.
- Retrieved content and metadata were available for inspection.

The execution was technically successful.

However, the first query did not provide a sufficiently direct answer in its top-ranked result.

Therefore, a broader corpus-grounded experiment was required to evaluate retrieval behavior across different questions.

### 7.10.4 Corpus-Grounded Retrieval Experiment

A representative query dataset was constructed using information extracted from the project's existing knowledge-base documents.

The dataset contains nine queries covering different application capabilities.

Each query was associated with:

- An expected answer.
- An expected source document.
- A retrieval query.
- A manual relevance assessment.

The questions were selected to evaluate retrieval across multiple topics rather than repeatedly testing a single document section.

#### Query Dataset

| ID | Query | Expected Source | Expected Information |
|---|---|---|---|
| Q01 | How is the prompt token budget calculated? | README 03 | `num_ctx - max_new_tokens - safety_margin` |
| Q02 | Which Ollama option receives the `max_new_tokens` setting? | README 03 | `num_predict` |
| Q03 | What are the two validation paths for generated structured JSON responses? | README 04 | JSON Schema validation and Pydantic model validation |
| Q04 | When is an assistant response stored during streaming generation? | README 05 | Only after the stream completes successfully |
| Q05 | What does the `AssistantStructuredResponse` model validate? | README 05 | Non-empty answer, confidence between 0 and 1, strict validation, and no unexpected fields |
| Q06 | How many prompt regression cases exist, and how many are selected by default? | README 06 | 10 cases exist; 6 are selected by default |
| Q07 | What are the default per-session and process-wide generation rate limits? | README 07 | 10 requests per session per 60 seconds and 20 requests per process per 60 seconds |
| Q08 | What happens to sessions and conversations when the FastAPI process restarts? | README 08 | In-memory sessions and conversations are cleared |
| Q09 | Which API endpoint checks local runtime availability and model readiness? | README 08 | `GET /api/ready` |

The expected answers were established from the source documents before interpreting the retrieval results.

This is important because relevance must be assessed against the actual information requested rather than the similarity of document titles alone.

#### Experimental Configuration

All nine queries were executed using the same retrieval service and persistent collection.

| Parameter | Value |
|---|---|
| Query count | 9 |
| Top-K | 5 |
| Embedding model | `intfloat/multilingual-e5-base` |
| Embedding dimension | 768 |
| Selected device | `cuda:0` |
| Vector database | Existing persistent ChromaDB collection |

The embedding model was loaded once and reused across the queries.

The same retrieval configuration was maintained throughout the experiment.

Each query requested up to five retrieved chunks.

### 7.10.5 Initial Retrieval Results

The first evaluation examined whether the top-ranked result directly supported the expected answer.

The initial observations were:

| Query | Top-1 Observation | Initial Assessment |
|---|---|---|
| Q01 | Retrieved content related to the output budget and `max_new_tokens`, but the first result required further inspection | Needs review |
| Q02 | Directly retrieved the Ollama option mapping in README 03 | Relevant |
| Q03 | Retrieved the structured JSON validation information in README 04 | Relevant |
| Q04 | Retrieved the streaming generation information in README 05 | Relevant |
| Q05 | The first result discussed message storage, while the fifth result contained the required validation constraints | Partial |
| Q06 | Retrieved the default case selection information in README 06 | Relevant |
| Q07 | Initially retrieved the per-session limit first, while the process-wide limit appeared in a later result | Partial |
| Q08 | Retrieved the process and data-boundary information in README 08 | Relevant |
| Q09 | Retrieved the health-check information in README 08 | Relevant |

The initial evaluation identified several areas requiring further inspection.

In particular:

- Q01 required a complete review of its ranking and supporting content.
- Q05 demonstrated that the required information existed in the retrieved set but was not presented optimally at Rank 1.
- Q07 required additional verification because the question requested two separate rate-limit values.

### 7.10.6 Q07 Follow-Up Retrieval Experiment

Q07 was selected for a focused follow-up experiment.

The original query was:

```text
What are the per-session and process-wide sliding-window generation rate limits, including their time windows?
```

The expected answer was:

| Rate Limit | Default | Window |
|---|---:|---|
| Per-session | 10 requests | 60 seconds |
| Process-wide | 20 requests | 60 seconds |

The query was executed again against the same persistent collection.

The retrieval service returned a direct match at Rank 1.

#### Actual Retrieval Result

| Field | Actual Value |
|---|---|
| Query | Q07 — Generation Rate Limits |
| Retrieved Rank | 1 |
| Source | `README_08_HADOTA_Local_AI_Assistant.md` |
| Section | `Configuration reference` |
| Distance | `0.153833` |
| Relevance | Exact match |

The top-ranked chunk contained both required values and their corresponding time windows.

Additional retrieved chunks also supported the same information.

#### Q07 Relevance Judgment

**Result: Relevant — Exact match.**

The follow-up experiment demonstrated that the retrieval service could retrieve a single chunk containing both requested rate-limit values.

This resolved the initial uncertainty associated with Q07.

### 7.10.7 Final Manual Relevance Assessment

After the Q07 follow-up experiment, the final manual assessment was:

| Query | Relevance at Rank 1 |
|---|---|
| Q01 | Needs review |
| Q02 | Relevant |
| Q03 | Relevant |
| Q04 | Relevant |
| Q05 | Partial |
| Q06 | Relevant |
| Q07 | Exact match |
| Q08 | Relevant |
| Q09 | Relevant |

The final assessment indicates:

- Seven queries produced a directly relevant top-ranked result.
- One query produced a partially relevant top-ranked result.
- One query requires further review.

Q07 is classified as an exact match because the retrieved chunk contained both required values.

Q05 remains partial because the first result did not provide the complete expected validation information, even though the required information was present at a later rank.

Q01 remains unresolved because the available inspection did not establish a sufficiently clear top-ranked match.

### 7.10.8 Interpretation of Retrieval Quality

The corpus-grounded experiment demonstrates that the retrieval service can retrieve relevant chunks from the actual knowledge base across different application topics.

The results also expose several limitations.

**1. Ranking quality is not uniform**

Some questions produce a directly relevant result at Rank 1, while others retrieve the required information at a lower rank.

**2. Relevant information may be distributed across multiple chunks**

A query may require multiple pieces of information that are not necessarily contained in the same retrieved chunk.

Q05 demonstrated this behavior.

**3. Semantic similarity does not guarantee exact information retrieval**

A chunk can be semantically related to a query without containing the specific information required to answer it.

**4. Top-K selection affects available context**

A relevant chunk appearing at Rank 5 may be omitted when a smaller K is selected.

**5. Source metadata remains important**

Document identifiers, file names, and section paths provide traceability and help determine whether retrieved content actually supports the query.

### 7.10.9 Limitations of the Experiment

The experiment represents an initial qualitative evaluation rather than a formal retrieval benchmark.

The following limitations apply:

- The dataset contains only nine queries.
- Relevance judgments were performed manually.
- The experiment does not establish generalization to unseen queries.
- The evaluation does not use a comprehensive ground-truth relevance dataset.
- The experiment does not establish statistically reliable retrieval performance.
- A relevant document appearing in the result list does not necessarily mean its content fully answers the query.

Therefore, the observed results must not be reported as formal Precision@K, Recall@K, MRR, or NDCG measurements.

A larger evaluation dataset with explicit relevance judgments would be required before calculating these metrics.

### 7.10.10 Full Regression Test Results

After completing the retrieval implementation and the associated validation work, the complete project regression test suite was executed.

The final test execution completed successfully.

**Full Regression Test Suite:**

| Metric | Actual Result |
|---|---:|
| Total Passed | 807 |
| Failed | 0 |
| Warnings | 28 |
| Execution Time | 146.76 seconds |
| Execution Duration | 2 minutes 26 seconds |

The final pytest summary was:

```text
====================== 807 passed, 28 warnings in 146.76s (0:02:26) ======================
```

#### Warning Analysis

The 28 warnings were reported from two test modules:

| Test Module | Warnings |
|---|---:|
| `tests/vector_store/test_chroma_store.py` | 11 |
| `tests/vector_store/test_indexer.py` | 17 |
| **Total** | **28** |

All reported warnings were associated with the ChromaDB legacy embedding function configuration.

The warning originated from:

```text
chromadb/api/models/CollectionCommon.py
```

The warning category was:

```text
DeprecationWarning: legacy embedding function config
```

These warnings did not cause test failures.

They should nevertheless be monitored because they indicate deprecated configuration behavior that may require future compatibility updates.

#### Regression Test Conclusion

The full regression execution confirms that all 807 tests in the executed project suite passed.

No test failures were reported.

This provides evidence that the retrieval implementation and associated changes did not introduce regressions detectable by the existing test suite.

However, a passing regression suite does not independently establish semantic retrieval quality. That property was evaluated separately through the real-corpus experiments.

### 7.10.11 Final Implementation Assessment

The implementation of the Semantic Retrieval Service completed the following engineering objectives:

| Objective | Result |
|---|---|
| Retrieval service architecture | Implemented |
| Dependency injection | Implemented |
| Existing model and encoder reuse | Verified |
| Query validation | Implemented and tested |
| Query prefix handling | Implemented and tested |
| Query embedding generation | Implemented and tested |
| Embedding integrity validation | Implemented and tested |
| Existing collection loading | Implemented and tested |
| Precomputed embedding search | Implemented and tested |
| Top-K retrieval | Implemented and tested |
| Retrieval result mapping | Implemented and tested |
| Metadata preservation | Implemented and tested |
| Ranking preservation | Implemented and tested |
| Empty result handling | Implemented and tested |
| Retrieval exception handling | Implemented and tested |
| Real persistent-corpus execution | Successfully executed |
| Corpus-grounded manual evaluation | Completed |
| Q07 follow-up verification | Exact match |
| Full project regression suite | 807 passed, 0 failed |

### 7.10.12 Engineering Decisions and Trade-Offs

Several engineering decisions were retained throughout the implementation.

**Existing model reuse**

The retrieval service uses the existing embedding model and encoder rather than introducing another model instance.

This preserves configuration consistency and avoids duplicated model lifecycle management.

**External query embedding generation**

Query embeddings are generated by the project's embedding subsystem and passed to ChromaDB through `query_embeddings`.

This maintains control over query preparation and embedding generation.

**Read-only retrieval**

The retrieval service operates on the existing persistent collection.

It does not regenerate document embeddings, re-index chunks, or rebuild the collection.

**Preservation of original metadata**

The complete metadata returned by ChromaDB is retained to support source traceability and future answer attribution.

**Separation of execution success and relevance**

Successful vector search execution is evaluated independently from the semantic relevance of retrieved content.

This prevents technical execution results from being misinterpreted as retrieval accuracy measurements.

**Qualitative evaluation**

The initial nine-query experiment provides practical observations about ranking behavior and relevance.

A formal benchmark remains outside the scope of this implementation.

### 7.10.13 Section 7 Final Conclusion

The Semantic Retrieval Service was successfully implemented and integrated with the existing embedding and vector storage infrastructure.

The complete retrieval pipeline now supports:

- Query validation and preparation.
- Multilingual query embedding generation.
- Embedding integrity validation.
- Top-K vector search.
- Structured retrieval result mapping.
- Metadata and source preservation.
- Ranking preservation.
- Empty-result handling.
- Retrieval and infrastructure failure handling.

The first real-corpus executions confirmed that the service can retrieve ranked chunks from the existing persistent knowledge base.

The subsequent nine-query experiment demonstrated useful retrieval behavior across different project topics, while also identifying ranking limitations that require further investigation.

The Q07 follow-up experiment successfully retrieved an exact match containing both requested rate-limit values.

The final full project regression test suite completed with:

- 807 passed.
- 0 failed.
- 28 warnings.

The implementation therefore satisfies the main engineering objectives of the Semantic Retrieval stage.

The remaining limitations concern retrieval relevance and ranking quality rather than the successful execution of the retrieval pipeline.

Section 7 establishes the retrieval interface required by the next stage of the RAG pipeline: constructing a context from retrieved chunks and using that context to generate grounded answers.

# 8. Retrieval Testing and Regression Validation

This section validates the implemented semantic retrieval path through focused tests and a full project regression run. The tests cover query validation, multilingual input preservation, query encoding, embedding integrity, ChromaDB access, Top-K boundaries, result mapping, source traceability, empty results, database failures, and read-only retrieval behavior.

## 8.1 Query Validation Tests

The retrieval service rejects non-string, empty, and whitespace-only queries. It trims leading and trailing whitespace while preserving meaningful internal whitespace.

The public `retrieve()` entry point was tested with five invalid inputs: an empty string, whitespace-only strings, `None`, and a numeric value. Each input raises `InvalidQueryError` before the encoder or vector store is called.

A separate test confirmed that `"  Semantic   Retrieval  "` is trimmed to `"Semantic   Retrieval"` before the query prefix is applied.

**Focused result:** 6 passed, 51 deselected.

## 8.2 Multilingual Query Tests

The query path was tested with an Arabic query and an Arabic-English mixed query:

- `ما هو الاسترجاع الدلالي؟`
- `إزاي أستخدم Semantic Retrieval في RAG؟`

Both tests verified that the query text reaches the encoder unchanged, with the `query: ` prefix applied, and that the resulting vector is passed to the vector store.

These tests use a mocked encoder. They establish that multilingual input is preserved at the service boundary; they do not measure the real model’s retrieval relevance for Arabic or mixed-language queries.

**Focused-suite result:** Both multilingual cases passed as part of the 90-test retrieval and adapter run.

## 8.3 Query Prefix and Encoder Invocation Tests

The tests verify that the `query: ` prefix is applied exactly once and that one retrieval request invokes the encoder once. The end-to-end service test also verifies that the encoded vector is passed to the store with the requested `top_k`.

**Focused result:** 2 passed, 57 deselected.

## 8.4 Query Embedding Integrity Tests

The retrieval service accepts a query embedding only when it:

- Is a NumPy array with shape `(768,)`.
- Uses `float32`.
- Contains only finite values.
- Is not a zero vector.
- Has an L2 norm approximately equal to `1.0`, within the configured tolerance.

The invalid-vector cases cover a zero vector, the wrong dimension, NaN, infinity, `float64`, a non-NumPy value, and a vector that is not normalized.

**Focused result:** 8 passed, 51 deselected.

## 8.5 ChromaDB Adapter Tests

The adapter tests cover persistent-client setup, loading and validating the existing collection, query failures, and the query contract. The query uses the externally generated vector through `query_embeddings`, passes `top_k` as ChromaDB’s `n_results`, and requests documents, metadata, and distances.

**Focused result:** 26 passed, 11 warnings.

The warnings are ChromaDB `DeprecationWarning`s related to the legacy embedding-function configuration.

## 8.6 Top-K Boundary Tests

The service accepts integer values from `1` through `20`. The tests cover valid values `1`, `3`, `5`, `10`, and `20`, and reject zero, negative values, values above the maximum, booleans, floats, strings, and `None`.

The service also uses `5` as its default `top_k`.

**Focused result:** 15 passed, 44 deselected.

## 8.7 Result Mapping and Ranking Tests

The response-mapping tests verify that ChromaDB’s nested response is mapped into `RetrievalResult` objects. IDs, documents, metadata, and distances are aligned by their result positions, and the order returned by ChromaDB is preserved.

Malformed responses—including missing fields, inconsistent result counts, invalid IDs, and non-finite distances—are rejected with `RetrievalResponseError`.

**Focused result:** 10 passed, 49 deselected.

## 8.8 Metadata and Source Traceability Tests

The mapping tests verify that each result retains its `document_id` and the corresponding metadata dictionary returned by ChromaDB. A missing or invalid source identifier is rejected rather than fabricated.

**Focused result:** 2 passed, 57 deselected.

## 8.9 Empty Results and Database Failure Tests

An empty ChromaDB response is a valid outcome and maps to an empty result list. Collection-loading and vector-search failures are surfaced as retrieval execution errors rather than being treated as empty results.

The tests also cover retrying collection loading after an initial failure and wrapping errors raised by the ChromaDB query adapter.

**Focused result:** 7 passed, 79 deselected, 1 warning.

## 8.10 Read-Only Retrieval and No-Reindexing Tests

A service-level test verifies that retrieval loads the existing collection and calls the query operation. It also verifies that the service does not call collection-creation or write operations such as `get_or_create_collection`, `add`, `upsert`, `delete`, or `reset`.

This test uses mocks to check the retrieval service boundary. No re-indexing of the project’s persistent collection was performed.

**Focused result:** 1 passed, 60 deselected.

## 8.11 Focused Retrieval Test Results

The retrieval and ChromaDB adapter tests were run together:

```text
python -m pytest tests/retrieval tests/vector_store/test_chroma_store.py -q

90 passed, 11 warnings in 15.13s
```

No focused retrieval or adapter test failed. The 11 warnings were ChromaDB deprecation warnings for the legacy embedding-function configuration.

## 8.12 Full Project Regression Test Results

The complete project test suite was run after adding the query-validation, multilingual-input, query-failure, and read-only retrieval tests:

```text
python -m pytest tests -q

816 passed, 28 warnings in 67.91s
```

The full suite completed with **zero failures**. The 28 warnings were ChromaDB deprecation warnings: 11 from `tests/vector_store/test_chroma_store.py` and 17 from `tests/vector_store/test_indexer.py`.

The retrieval tests validate input handling, service orchestration, response mapping, and failure behavior. The automated multilingual tests verify preservation of Arabic and mixed-language query text; they do not constitute a real-corpus retrieval-quality benchmark.

# 9 Real-Corpus Semantic Retrieval Experiments

## 9.1 Inspect the Existing Knowledge Base

The processed knowledge base contained 228 chunks, 6 documents, and 6 page records.

The documents were:

- `README_03_Local_Runtime_Engineering.md` — 32 chunks
- `README_04_prompt_construction_and_structured_output.md` — 22 chunks
- `README_05_end_to_end_local_ai_assistant.md` — 69 chunks
- `README_06_prompt_regression_testing.md` — 48 chunks
- `README_07_hadota_web_chat.md` — 15 chunks
- `README_08_HADOTA_Local_AI_Assistant.md` — 42 chunks

All 228 chunk IDs were unique. No chunks were empty, and every chunk referenced an existing parent document. The corpus contained Latin-script text and no Arabic-script chunks. Therefore, Arabic-query experiments evaluated cross-language retrieval from Arabic queries to English source material.

The persistent ChromaDB collection was `hadota_chunks_e5_base_v1`. It contained 228 records. A source-to-store integrity check found 228 source IDs and 228 stored IDs, with no missing or unexpected IDs.

The inspected collection used the `intfloat/multilingual-e5-base` embedding model, revision `ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610`, 768 dimensions, and cosine distance.

## 9.2 Build a Representative Query Dataset

The following five positive queries were selected from actual corpus content:

| ID | Query | Category | Expected source evidence |
|---|---|---|---|
| Q1 | How does the runtime integration layer separate application-level generation requests from the underlying LLM runtime? | English conceptual | `README_03_Local_Runtime_Engineering.md`, Overview and Runtime Architecture |
| Q2 | How is `max_new_tokens` mapped to Ollama's generation options? | English technical term | `README_03_Local_Runtime_Engineering.md`, Generation Option Mapping |
| Q3 | كيف يتم تمرير `max_new_tokens` إلى خيارات التوليد في Ollama؟ | Arabic | The English Generation Option Mapping section |
| Q4 | إزاي `ContextWindowManager` بيحسب `prompt_budget` قبل ما يختار الرسائل؟ | Mixed language | `README_03_Local_Runtime_Engineering.md`, Context-Window Management |
| Q5 | How does the structured generation workflow prevent invalid output from being stored as a successful assistant response? | English contextual | `README_04_prompt_construction_and_structured_output.md`, Conversation Service Integration and Structured Generation Workflow |

A required negative-control query was used for the no-meaningful-match experiment:

> How does the water cycle move water through evaporation and condensation?

## 9.3 English Query Experiments

### Q1 — Runtime Integration

The query returned five results. The Overview chunk from `README_03_Local_Runtime_Engineering.md` ranked first, with a cosine distance of `0.122236`. Its text directly stated that the implementation separates application-level generation requests from the underlying LLM runtime.

Runtime Architecture ranked third, and Runtime Interface ranked fourth. Both provided additional supporting detail about the request flow and the boundary between orchestration and the concrete runtime.

### Q2 — Generation Option Mapping

The query returned five results. Generation Option Mapping ranked first, with a cosine distance of `0.090821`. The retrieved text explicitly stated that `max_new_tokens` maps to Ollama's `num_predict` option.

The remaining results included configuration and environment sections. They were related to generation settings but did not state the mapping as directly as the first result.

## 9.4 Arabic Query Experiments

Q3 returned the English Generation Option Mapping chunk in first place, with a cosine distance of `0.118570`. The retrieved source explicitly mapped `max_new_tokens` to `num_predict`.

This experiment demonstrated cross-language retrieval for this Arabic query against English-only source content. It does not establish performance across a broad Arabic query set.

## 9.5 Mixed-Language Query Experiments

Q4 returned the English Context-Window Management chunk in first place, with a cosine distance of `0.127029`. The retrieved text included the expected formula:

```text
prompt_budget = num_ctx - max_new_tokens - safety_margin
```

Other results provided broader context about conversation management and application architecture.

## 9.6 Specific Technical Term Retrieval

Q2 served as the specific technical-term experiment. The result ranked first and returned the exact mapping:

```text
max_new_tokens -> num_predict
```

The result confirms retrieval of this specific term and its documented Ollama option in the inspected corpus.

## 9.7 Conceptual and Contextual Query Retrieval

Q1 tested a conceptual question about separating application requests from runtime execution. Its Overview result ranked first and directly answered the question. Runtime Architecture and Runtime Interface appeared in the top five as supporting context.

Q5 tested a contextual question about validation before storing a structured assistant response. It returned:

1. Conversation Service Integration — distance `0.098922`
2. Structured Generation Workflow — distance `0.128327`
3. Structured Response Flow in `README_05_end_to_end_local_ai_assistant.md` — distance `0.133232`
4. Incomplete-generation risk — distance `0.145252`
5. Conversation-service behavior for incomplete generation — distance `0.149842`

The first result directly stated that structured output is validated before storage and that invalid output is treated as a failure. The second and third results independently supported the rule that storage occurs only after successful validation. The last two results provided related failure-handling context.

## 9.8 No-Meaningful-Match Query Experiment

The water-cycle query returned five nearest chunks, but none addressed evaporation, condensation, precipitation, or the water cycle.

The nearest result had a distance of `0.190779`. The other results had distances from `0.201752` to `0.207780` and covered unrelated application, configuration, and runtime topics.

The retriever returned nearest neighbors despite the absence of a meaningful match. This experiment does not show an abstention or rejection behavior.

## 9.9 Top-K Comparison: 1, 3, 5, and 10

Q1 was run with `top_k` values of 1, 3, 5, and 10. Each result set preserved the same ranking prefix and added further results.

| `top_k` | Observed result pattern |
|---:|---|
| 1 | The direct Overview answer only |
| 3 | Added Goals and Scope and Runtime Architecture as useful context |
| 5 | Added Runtime Interface and the broader Learning Objectives section |
| 10 | Added runtime dependency, supported runtime, adapter, separation-of-responsibilities, and outcome sections |

Increasing `top_k` expanded the retrieved context. Some added results were more general than the direct answer. For this query, the first result remained stable, and the additional results were related to runtime integration to varying degrees.

This comparison is an observed example, not a general determination of an optimal `top_k`.

## 9.10 Inspect Retrieved Chunks and Source Metadata

The retrieval results exposed these top-level fields:

- `chunk_id`
- `document_id`
- `distance`
- `metadata`
- `text`

The metadata included source file and path, section path, page number, chunk index, character offsets, content hash, chunking settings, and embedding model, revision, and dimension.

For example, Q1's first result had chunk ID `b3828c5a9762438c1a6af3b4470956fa05657ce9747aee1786ca319c0e46d2a0` and document ID `5eaa2f3a4137bbd8`. Its metadata identified `README_03_Local_Runtime_Engineering.md`, the Overview section, page 1, chunk index 1, and character offsets 33–626.

The `section_path` value in metadata was a JSON-encoded string. It remained readable and identifiable, but was not represented there as a native list.

## 9.11 Manual Relevance Assessment

Results were reviewed manually against the meaning of each query. The assessment used three qualitative levels:

- **Direct:** contains the expected answer or evidence.
- **Partial:** provides relevant supporting context but not the direct answer.
- **No meaningful match:** does not address the query.

For Q1, the first five results were assessed as follows:

| Rank | Section | Assessment |
|---:|---|---|
| 1 | Overview | Direct |
| 2 | Goals and Scope | Partial |
| 3 | Runtime Architecture | Direct supporting evidence |
| 4 | Runtime Interface | Direct supporting evidence |
| 5 | Learning Objectives | Partial |

For Q2 and Q3, Generation Option Mapping ranked first and directly stated the `max_new_tokens` to `num_predict` mapping. The configuration results provided secondary context. The project-structure result in Q3 did not provide the mapping.

For Q4, Context-Window Management ranked first and contained the expected formula. The other top-five results described related architecture and conversation-management components, but did not state the formula as directly.

For Q5, the first three results directly supported the validation-before-storage answer. The last two provided partial context about preventing incomplete or failed responses from being stored as successful turns.

For the water-cycle negative control, none of the five retrieved results was a meaningful match.

These are manual judgments on the observed queries and results, not a large-scale relevance benchmark.

## 9.12 Analyze Retrieval Errors and Failure Patterns

### Observed strengths

- All five positive queries returned their expected direct evidence in the first position.
- The Arabic query retrieved the relevant English source.
- The mixed-language query retrieved the relevant English source and formula.
- Technical-term retrieval returned the exact documented option mapping.
- Retrieved chunks carried identifiers and metadata sufficient to trace them to their source document, section, and offsets.
- Changing `top_k` did not change the observed ranking prefix for Q1.

### Observed limitations and failure patterns

- The negative-control query still returned five nearest neighbors, none of which was relevant. The current observed retrieval behavior does not abstain when no meaningful match exists.
- Relevant positive queries in this small sample had distances from `0.090821` to `0.127029`; the negative query's nearest result had distance `0.190779`. This observed separation is not enough to define a general distance threshold.
- The experiments used a small, manually selected query set, with one Arabic and one mixed-language query. The corpus contained no Arabic chunks, so these runs do not evaluate retrieval against Arabic source documents.
- Higher `top_k` values returned broader supporting material, including sections less directly related to the question.
- The embedding model loader emitted a `FutureWarning`: `get_sentence_embedding_dimension()` has been renamed to `get_embedding_dimension()`. It did not prevent model loading or retrieval.
- The experiment code used `RetrievalService`'s existing-collection loading path and queried the collection; it did not call the indexing pipeline. The collection count was not rechecked after the experiments.

### Overall finding

On the inspected real corpus, focused English, Arabic, and mixed-language queries retrieved their expected English evidence at rank 1. The clearest observed failure mode was the lack of meaningful-match abstention: an unrelated query still received nearest-neighbor results. The small, manually assessed sample supports these observations but is not a comprehensive retrieval benchmark.

# 10 Retrieval Results Analysis and Interpretation

## 10.1 Ranking Consistency

The Q1 English conceptual query was executed three times with `top_k=5` using the same embedding configuration and persistent collection.

All three runs returned the same ordered chunk IDs and the same distance values. The first result was the Overview chunk from `README_03_Local_Runtime_Engineering.md`, followed by Goals and Scope, Runtime Architecture, Runtime Interface, and Learning Objectives.

This confirms ranking consistency across these three repeated calls under the inspected setup. It does not establish reproducibility across different model revisions, devices, collection rebuilds, or environments.

## 10.2 Cosine Distance Distribution

The table summarizes the first and fifth result distances recorded for the positive queries, along with the negative-control query.

| Query | First result distance | Fifth result distance |
|---|---:|---:|
| Q1 — English conceptual | 0.122236 | 0.155164 |
| Q2 — English technical | 0.090821 | 0.159106 |
| Q3 — Arabic | 0.118570 | 0.164555 |
| Q4 — Mixed language | 0.127029 | 0.189135 |
| Q5 — English contextual | 0.098922 | 0.149842 |
| Negative control — water cycle | 0.190779 | 0.207781 |

Lower cosine distance ranked closer in these results. The first results for the five positive queries ranged from `0.090821` to `0.127029`. The negative-control query's first result had a distance of `0.190779`.

The positive and negative examples are few and manually selected. The fifth Q4 result had a distance of `0.189135`, close to the negative query's first result. These observations do not justify a general distance threshold.

## 10.3 Relevant and Irrelevant Retrieved Chunks

Relevance depended on the specific question, not only on whether a chunk discussed the same broad topic.

- For Q1, Overview directly answered the question. Runtime Architecture and Runtime Interface provided direct supporting context. Goals and Scope and Learning Objectives were partially relevant.
- For Q2 and Q3, Generation Option Mapping directly stated that `max_new_tokens` maps to `num_predict`. Configuration results provided secondary context. The Streaming Generation result for Q2 did not explain the requested mapping.
- For Q4, Context-Window Management directly provided the `prompt_budget` formula. Other architecture and conversation-management chunks provided related but less direct context.
- For Q5, Conversation Service Integration, Structured Generation Workflow, and Structured Response Flow supported the validation-before-storage answer. Incomplete-generation results provided related failure-handling context.
- For the water-cycle negative control, none of the five retrieved chunks was a meaningful match.

The negative control shows that nearest-neighbor results can be returned even when their content does not answer the query.

## 10.4 Arabic and English Retrieval Observations

The English Q1 and Q2 queries retrieved their expected evidence in first place. The Arabic Q3 query retrieved the English Generation Option Mapping section in first place. The mixed-language Q4 query retrieved the English Context-Window Management section in first place.

The inspected knowledge base contained English-script content and no Arabic-script chunks. These results demonstrate cross-language retrieval for the tested Arabic and mixed-language queries, but the sample contains only one query of each type and does not assess retrieval from Arabic source documents.

## 10.5 Impact of Chunk Structure on Retrieval

Four retrieved chunks from `README_03_Local_Runtime_Engineering.md` were inspected:

| Section | Chunk index | Character range | Actual content length | Configured chunk size |
|---|---:|---:|---:|---:|
| Overview | 1 | 33–626 | 593 | 1200 |
| Runtime Architecture | 3 | 1084–1904 | 820 | 1200 |
| Generation Option Mapping | 13 | 5357–5777 | 420 | 1200 |
| Context-Window Management | 18 | 8038–8706 | 668 | 1200 |

For these chunks, the actual content lengths matched their recorded character-range lengths. The retrieved sections aligned with the source material needed to answer their corresponding queries.

This supports the observation that these section-aligned chunks provided coherent retrieval evidence in the inspected examples. No alternative chunk sizes, overlap settings, or chunking strategies were compared, so the experiments do not establish that the current chunk size is optimal.

## 10.6 Top-K Trade-Offs

Q1 was compared at `top_k` values of 1, 3, 5, and 10. Each larger result set preserved the earlier ranking prefix.

- `top_k=1` returned the direct Overview answer.
- `top_k=3` added Goals and Scope and Runtime Architecture.
- `top_k=5` added Runtime Interface and broader Learning Objectives context.
- `top_k=10` added further runtime, adapter, and separation-of-responsibilities sections with varying degrees of directness.

For this query, `top_k=3` added useful supporting context while keeping the result set compact. Larger values returned broader material. This is an observation for one query, not a general `top_k` recommendation.

## 10.7 Limitations of Qualitative Retrieval Evaluation

The evaluation used five positive queries and one negative-control query. It included one Arabic query and one mixed-language query, while the inspected corpus contained no Arabic-script chunks.

Relevance judgments were manual and qualitative. There was no independent relevance-labeling set, broad benchmark, or statistical evaluation. The repeated ranking check covered one query, one `top_k` value, and three calls under the same setup.

Observed distance ranges are descriptive only. They do not define a calibrated acceptance threshold or prove that the retrieval system can reliably distinguish all relevant queries from no-match queries.

## 10.8 Potential Improvements for Future Advanced RAG

Future evaluation could:

- Expand the query dataset with paraphrases, additional technical topics, and multiple queries per language category.
- Add Arabic source documents if Arabic-to-Arabic retrieval is a project requirement.
- Create independent graded relevance judgments for each query and candidate chunk.
- Report metrics such as `Recall@K`, `MRR`, and `nDCG@K` alongside manual review.
- Build a larger negative-query set and validate any no-match or abstention policy before selecting a distance threshold.
- Compare chunk sizes, section-boundary behavior, and overlap settings using the same fixed query and relevance dataset.
- Evaluate hybrid retrieval or reranking as separate experiments against the same baseline.
- Update the embedding model loader to use `get_embedding_dimension()` instead of the deprecated `get_sentence_embedding_dimension()` method.

### Overall Finding

The inspected queries produced stable rankings across three repeated Q1 calls, and all five positive queries retrieved their expected evidence in first place. The Arabic and mixed-language examples retrieved English source chunks successfully. The negative control returned nearest neighbors without a meaningful match, so reliable no-match handling remains an unverified capability. The small qualitative sample supports these observations but is not a comprehensive retrieval benchmark.

# 11 Persistence Integrity and Final Verification

## 11.1 Verify the Existing Collection Count

The existing collection was loaded using `ChromaStore.load_existing_collection()`.

| Check | Result |
|---|---:|
| Collection | `hadota_chunks_e5_base_v1` |
| Record count before final verification | 228 |
| Record count after the instrumented retrieval | 228 |

The current count matches the 228 records observed during the earlier knowledge-base inspection.

## 11.2 Verify Stored Embeddings Remain Unchanged

The processed embedding artifacts included `embeddings.npz` and `manifest.json`. The manifest recorded 228 embeddings with dimension 768, using `intfloat/multilingual-e5-base` at revision `ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610`.

The NPZ file's SHA-256 matched the checksum recorded in the manifest:

```text
1587343fa3e0c2b0bdca75999572684de5d6f1a247f08842c86cefcacfdc773e
```

The stored Chroma embeddings were aligned to the baseline by chunk ID:

- Baseline embeddings: 228
- Stored embeddings: 228
- Missing IDs: 0
- Unexpected IDs: 0
- Maximum absolute vector difference: `1.490116119e-08`
- Equality within `atol=1e-7` and `rtol=0`: `True`

The vectors were not bit-for-bit identical (`np.array_equal` returned `False`), but they matched numerically within the stated tolerance. No material vector change was detected.

## 11.3 Verify Collection Configuration

The loaded collection matched the configured collection name and expected embedding metadata:

| Setting | Expected | Stored |
|---|---|---|
| Collection name | `hadota_chunks_e5_base_v1` | `hadota_chunks_e5_base_v1` |
| Embedding model | `intfloat/multilingual-e5-base` | `intfloat/multilingual-e5-base` |
| Embedding revision | `ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610` | `ea6fe3baa7f6bfe27fbc99fde19d01b3e2bca610` |
| Embedding dimension | 768 | 768 |
| Distance metric | `cosine` | `cosine` |
| Stored HNSW distance space | `cosine` | `cosine` |
| Collection count | 228 | 228 |

The application successfully loaded the existing collection and validated its configuration.

## 11.4 Confirm No Re-Indexing or Document Embedding Generation

An instrumented retrieval call produced the following call counts:

| Operation | Calls |
|---|---:|
| Query text encoding | 1 |
| Document batch encoding | 0 |
| Existing collection load | 1 |
| Vector query | 1 |
| `get_or_create_collection` | 0 |

The retrieval call used the existing collection, encoded the query once, and performed one vector query. It did not generate document embeddings or use the collection-creation path. The collection still contained 228 records afterward.

## 11.5 Final Retrieval Integrity Results

The final verification found:

- The persistent collection remained at 228 records.
- Baseline and stored chunk ID sets matched, with no missing or unexpected IDs.
- Stored vectors matched the processed embedding artifact numerically within `1e-7`; the maximum observed difference was approximately `1.49 × 10⁻⁸`.
- Collection name, embedding model, revision, dimension, and cosine-distance configuration matched the project settings.
- The instrumented retrieval path encoded one query, generated no document-batch embeddings, loaded the existing collection, and did not create a collection.

The model loader emitted a `FutureWarning` because `get_sentence_embedding_dimension()` has been renamed to `get_embedding_dimension()`. The warning did not prevent model loading or retrieval.

### Overall Finding

The final checks found no missing or unexpected records, no meaningful embedding-vector differences from the processed baseline, and no evidence of re-indexing during retrieval. The vectors were numerically equivalent within the tested tolerance, although not bit-for-bit identical.

# 12 Final Results and Interpretation

## 12.1 Implementation Summary

The semantic retrieval implementation:

- Validates and normalizes the query and validates `top_k`.
- Encodes the query with the configured `intfloat/multilingual-e5-base` model and query prefix.
- Searches the existing persistent ChromaDB collection using cosine distance.
- Maps retrieved chunks into results containing identifiers, text, distance, and source metadata.
- Loads the existing collection for retrieval; it does not re-index documents in the retrieval path.

## 12.2 Final Retrieval Architecture

```text
User query and top_k
        |
        v
Validate and normalize input
        |
        v
Prepare query prefix and encode query
        |
        v
Query embedding (768 dimensions)
        |
        v
Load existing ChromaDB collection
        |
        v
Cosine nearest-neighbor query
        |
        v
Map IDs, text, distances, and metadata
        |
        v
Ranked retrieval results
```

The retrieval flow does not call Ollama for answer generation. It encodes the query and searches the existing collection of document embeddings.

## 12.3 Actual Test Results

According to the pytest outputs shared during the project work:

- Focused retrieval and Chroma adapter tests: **90 passed**, with **11 warnings**, in 15.13 seconds.
- Full project test suite (`python -m pytest tests -q`): **816 passed**, with **28 warnings**, in 67.91 seconds.

The focused coverage included query validation, multilingual and mixed-language input, query prefix and encoder behavior, embedding integrity, Chroma adapter behavior, Top-K boundaries, result mapping, metadata, empty results, database failures, and read-only retrieval.

The full-suite result was reported by the user and was not rerun during final analysis. Warnings included Chroma deprecation notices for legacy embedding-function configuration.

## 12.4 Real-Corpus Experiment Results

The inspected knowledge base contained 228 chunks across six English-script documents.

| Query | First retrieved source section | Distance | Outcome |
|---|---|---:|---|
| Q1 — English conceptual | README_03 — Overview | 0.122236 | Direct answer |
| Q2 — English technical term | README_03 — Generation Option Mapping | 0.090821 | Direct answer |
| Q3 — Arabic | README_03 — Generation Option Mapping | 0.118570 | Direct English evidence retrieved |
| Q4 — Mixed language | README_03 — Context-Window Management | 0.127029 | Direct formula retrieved |
| Q5 — English contextual | README_04 — Conversation Service Integration | 0.098922 | Direct answer |
| Negative control — water cycle | README_05 — Overview | 0.190779 | No meaningful match |

All five positive queries retrieved their expected evidence in the first position. The negative-control query still returned five nearest neighbors, none of which addressed the water cycle.

## 12.5 Engineering Decisions and Trade-Offs

| Decision | Benefit observed | Trade-off |
|---|---|---|
| `intfloat/multilingual-e5-base` with a query prefix | The tested English, Arabic, and mixed-language queries retrieved relevant English evidence. | The language sample was small and did not include Arabic source documents. |
| Persistent ChromaDB collection with cosine distance | Enabled local nearest-neighbor retrieval over stored document vectors. | No calibrated no-match threshold was established. |
| Section-aware recursive Markdown chunking | Inspected chunks aligned with useful sections and preserved source offsets. | Alternative chunk sizes and overlap settings were not compared. |
| Configurable `top_k` | Allowed comparison of 1, 3, 5, and 10 results; rankings preserved their earlier prefixes. | Larger result sets included broader, less direct context. |
| Source metadata in retrieval results | Enabled tracing chunks to documents, sections, offsets, and content hashes. | `section_path` was serialized as a JSON string in metadata. |

## 12.6 Known Limitations

- The evaluation used five positive queries and one negative control.
- Only one Arabic query and one mixed-language query were tested.
- The inspected corpus contained no Arabic-script chunks.
- Relevance judgments were manual and qualitative; no independent relevance dataset or benchmark metrics were used.
- The retriever returned nearest neighbors for the negative-control query instead of abstaining.
- Observed distances do not establish a general acceptance threshold.
- Chunking alternatives and reranking were not evaluated.
- Stored embeddings were numerically close to the baseline within `1e-7`, but not bit-for-bit identical; the maximum absolute difference was `1.490116119e-08`.
- The embedding model loader emitted a `FutureWarning` because `get_sentence_embedding_dimension()` has been renamed to `get_embedding_dimension()`.

## 12.7 Acceptance Criteria

| Criterion | Status | Evidence |
|---|---|---|
| Existing collection has the expected name and 228 records | Met | Final collection count was 228. |
| Stored IDs match the 228 baseline IDs | Met | No missing or unexpected IDs. |
| Stored vectors match the baseline numerically within `1e-7` | Met | Maximum absolute difference was `1.490116119e-08`; exact bitwise equality was not observed. |
| Model, revision, dimension, and cosine configuration match | Met | Expected and stored collection metadata matched. |
| Retrieval uses the existing collection without document re-embedding or collection creation | Met | Instrumented run: one query encoding, zero document-batch encodings, one existing-collection load, one vector query, and zero `get_or_create_collection` calls. |
| Positive real-corpus queries retrieve their expected evidence at rank 1 | Met for the tested sample | All five positive queries returned the expected evidence first. |
| Results retain source traceability | Met | Results included chunk and document IDs plus source and chunk metadata. |
| Repeated Q1 ranking is stable under the same setup | Met for the tested repetitions | Three runs returned identical ordered chunk IDs and distances. |
| Unrelated queries are rejected or produce no results | Not met as a system behavior | The negative control returned five unrelated nearest neighbors; no abstention behavior was demonstrated. |

### Final Interpretation

The implementation passed the reported regression suite and the inspected persistence, configuration, and retrieval-integrity checks. All five positive real-corpus queries retrieved their expected evidence at rank 1, including the Arabic and mixed-language examples against English source content. The main demonstrated limitation is no-match handling: the retriever returns nearest neighbors even when they are not meaningful matches. These findings describe the tested repository and small experiment set; they do not constitute a broad retrieval benchmark.

# 13 Handoff

## 13.1 Retrieval Service Public Interface

The public retrieval method is:

```python
RetrievalService.retrieve(
    query: str,
    top_k: int = 5,
) -> list[RetrievalResult]
```

`RetrievalService` is constructed with an `EmbeddingEncoder`, a `ChromaStore`, and an `EmbeddingConfig`.

The service validates and trims the query before encoding. The configured maximum `top_k` is 20. Retrieval loads the existing collection and returns ranked results; it does not generate an answer.

## 13.2 Retrieval Result Contract

Each result contains:

```text
RetrievalResult
├── chunk_id: str
├── document_id: str
├── distance: float
├── metadata: dict
└── text: str
```

Metadata includes source and chunk details such as `file_name`, `source_path`, `section_path`, `page_number`, `chunk_index`, character offsets, and `content_hash`.

Results are ordered by cosine distance, with lower values ranking closer in the observed configuration. Distance is a retrieval measure, not a calibrated confidence score.

## 13.3 Source Attribution Requirements

Grounded answer generation should:

- Use only retrieved chunks that support the associated answer claims.
- Preserve source metadata alongside each chunk.
- Present human-readable attribution using `file_name` and `section_path`.
- Retain `chunk_id` and `document_id` for internal traceability.
- Use character offsets when precise source location is required.
- Avoid relying on `page_number` alone for Markdown documents.
- Never invent source names, sections, or locations.

## 13.4 Empty and Weak Retrieval Handling

An empty result list means no chunks were returned. A downstream answer generator should not present an unsupported response as grounded.

A non-empty result list does not guarantee relevance. The water-cycle negative control returned five nearest neighbors, but none was meaningful for the query.

The current retriever has no demonstrated abstention behavior or calibrated distance threshold. The downstream integration must not treat distance as confidence or assume every returned chunk is usable evidence. A relevance or no-answer policy requires separate validation.

## 13.5 Representative Arabic and English Retrieval Examples

| Query language | Query | First retrieved source | Distance | Retrieved evidence |
|---|---|---|---:|---|
| English | How is `max_new_tokens` mapped to Ollama's generation options? | README_03 — Generation Option Mapping | 0.090821 | `max_new_tokens` maps to Ollama's `num_predict` option. |
| Arabic | كيف يتم تمرير `max_new_tokens` إلى خيارات التوليد في Ollama؟ | README_03 — Generation Option Mapping | 0.118570 | The same English source chunk answered the Arabic query. |

These are retrieval examples, not LLM-generated answers. The Arabic example demonstrates cross-language retrieval against English source content for this query.

## 13.6 Integration Requirements for Grounded Answer Generation

The answer-generation layer should:

1. Call `retrieve(query, top_k)` and consume the returned `RetrievalResult` objects.
2. Keep each chunk's text attached to its source metadata while assembling context.
3. Use a chunk as evidence only when its content supports the claim being written.
4. Handle empty results, weak or irrelevant results, and retrieval exceptions explicitly.
5. Avoid interpreting cosine distance as confidence or applying an unvalidated threshold.
6. Reuse the existing persistent collection rather than re-indexing documents during answer generation.
7. Define an answer-language policy. For example, an Arabic answer may cite an English source, but generated-answer behavior was not evaluated in these retrieval experiments.

### Handoff Boundary

The verified work provides validated semantic retrieval, ranked chunks, and source metadata. It does not provide a verified answer-generation prompt, a no-match abstention policy, or generated-answer citation behavior. Those capabilities require their own integration and evaluation.

# 14 Technical References

## 14.1 Multilingual E5 Documentation

- [Model card: `intfloat/multilingual-e5-base`](https://huggingface.co/intfloat/multilingual-e5-base) — model usage and the recommended `query: ` and `passage: ` prefixes, including for non-English text.
- [Multilingual E5: A Technical Report](https://arxiv.org/abs/2402.05672) — training methodology and evaluation background for the multilingual E5 models.

## 14.2 ChromaDB Query Documentation

- [ChromaDB Usage Guide: Querying a Collection](https://github.com/chroma-core/docs/blob/main/docs/usage-guide.md#querying-a-collection) — querying with supplied embeddings, setting `n_results`, filtering by metadata or document content, and selecting returned fields with `include`.

## 14.3 Sentence Transformers Documentation

- [Sentence Transformers Usage](https://www.sbert.net/docs/sentence_transformer/usage/usage.html) — model usage and encoding methods, including `encode_query()` and `encode_document()` for retrieval workflows.
- [SentenceTransformer API Reference](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html) — `encode()` parameters and output behavior, including `normalize_embeddings`.

The project uses `encode()` with explicit E5 query prefixes. The E5 model card is the model-specific reference for those prefixes.

## 14.4 Pydantic Documentation

- [Pydantic Models](https://docs.pydantic.dev/latest/concepts/models/) — `BaseModel` behavior, model validation, and serialization.
- [Pydantic Fields](https://docs.pydantic.dev/latest/concepts/fields/) — field definitions, defaults, constraints, and field metadata.

These references support the project's validated retrieval configuration and result contracts.

## 14.5 Pytest Documentation

- [How to invoke pytest](https://docs.pytest.org/en/stable/how-to/usage.html) — running the full suite or selecting a specific test.
- [How to use fixtures](https://docs.pytest.org/en/stable/how-to/fixtures.html) — shared test setup and dependencies.
- [How to parametrize fixtures and test functions](https://docs.pytest.org/en/stable/how-to/parametrize.html) — testing multiple input cases, including parameterized query-validation tests.
