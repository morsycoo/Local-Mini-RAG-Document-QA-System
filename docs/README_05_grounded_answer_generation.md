# Grounded Answer Generation

## Project

**Project:** Local Mini RAG Document QA System  
**Notebook:** `notebooks/05_grounded_answer_generation.ipynb`  
**Implementation:** Python application modules under `app/rag/`  
**Vector store:** Persistent ChromaDB collection  
**Embedding model:** `intfloat/multilingual-e5-base`  
**Generation runtime:** Local Ollama  
**Model used in the recorded experiments:** `qwen3.8:27b`

---

## 1. Overview

This work added a grounded answer-generation layer on top of the existing semantic retrieval pipeline.

The system retrieves relevant chunks from the existing knowledge base, prepares a bounded evidence context, constructs a prompt, generates a structured answer through the existing runtime interface, validates the returned data, and maps accepted evidence IDs to source citations.

The implementation reuses the existing embedding, ChromaDB, runtime, configuration, and structured-output components. It does not replace the existing retrieval system or create a separate indexing pipeline.

The work included:

- RAG-specific answer and citation models.
- Evidence selection under a token budget.
- A grounded prompt builder.
- Structured generation and response validation.
- A service that coordinates retrieval, evidence preparation, generation, and citations.
- Focused unit tests, full-project regression tests, real-corpus experiments, and persistence-integrity checks.

---

## 2. Goals and Scope

### 2.1 Goals

The goals were to:

1. Define a response contract for grounded answers and insufficient evidence.
2. represent retrieved passages as request-scoped evidence items.
3. Keep the final prompt within the configured context budget.
4. Require generated answers to identify the evidence IDs they use.
5. Build citations from trusted retrieval metadata.
6. Reject malformed or unsupported evidence references.
7. Verify the behavior with focused tests and real local-model experiments.
8. Confirm that retrieval and generation reuse the existing collection without re-indexing documents.

### 2.2 Scope

This work covers the grounded-generation workflow and its tests. It does not claim to provide:

- A broad quantitative retrieval benchmark.
- A formal measurement of answer faithfulness or citation precision.
- A guarantee that the model will resist every instruction-like passage.
- A production-scale latency or load evaluation.
- Arabic-source-document coverage. The inspected knowledge base was English-language content; Arabic queries were tested against that content.

---

## 3. Existing Retrieval and Runtime Baseline

The grounded-generation implementation uses the existing retrieval service, embedding encoder, ChromaDB adapter, runtime interface, and generation schemas.

The recorded knowledge-base state was:

| Property | Observed value |
|---|---:|
| ChromaDB collection | `hadota_chunks_e5_base_v1` |
| Collection records | 228 |
| Processed chunks | 228 |
| Source Markdown documents | 6 |
| Embedding model | `intfloat/multilingual-e5-base` |
| Embedding dimension | 768 |
| Distance metric | cosine |
| Embedding device during notebook experiments | `cuda:0` |

The six inspected source documents were English Markdown files. The existing embedding artifact and collection were used for the experiments; this work did not require rebuilding the knowledge base.

### 3.1 Runtime Configuration

The recorded local generation configuration was:

```text
ollama_host: http://127.0.0.1:11434
model_name: qwen3.8:27b
num_ctx: 4096
max_new_tokens: 512
temperature: 0.0
request_timeout_seconds: 120.0
keep_alive: 5m
think: False
```

The Ollama model was available locally:

```text
NAME           ID              SIZE
qwen3.8:27b    aaee06c39dcf    17 GB
```

The embedding model loaded on `cuda:0`. The load emitted a non-blocking `FutureWarning` because the project currently calls `get_sentence_embedding_dimension()`, which has been renamed to `get_embedding_dimension()`.

---

## 4. Grounded Answer and Citation Contracts

### 4.1 Grounded Answer

The RAG-specific response model is `GroundedAnswer`. Its response includes:

```json
{
  "status": "answered",
  "answer": "The evidence-supported response.",
  "evidence_ids": ["E1", "E2"]
}
```

The supported status values are:

- `answered`
- `insufficient_evidence`

The contract requires:

- A non-empty answer string.
- Evidence IDs matching the defined identifier format.
- No duplicate evidence IDs.
- At least one evidence ID for an `answered` result.
- An empty evidence-ID list for an `insufficient_evidence` result.
- No unexpected fields.

The insufficient-evidence response makes abstention explicit instead of presenting an unsupported answer as grounded.

### 4.2 Citation

A user-facing citation contains an evidence ID and source details:

```json
{
  "evidence_id": "E1",
  "file_name": "README_03_Local_Runtime_Engineering.md",
  "section_path": [
    "Local LLM Runtime Engineering",
    "Overview"
  ]
}
```

The citation model validates the data shape. The service constructs citations from trusted retrieval metadata after checking that returned evidence IDs belong to the current request.

Internal traceability fields such as `chunk_id` and `document_id` remain available inside the application but are not exposed as the user-facing citation fields in this contract.

### 4.3 Evidence-ID Validation

Evidence identifiers such as `E1` and `E2` are request-scoped. The model validates their format and rejects duplicates. The service separately checks membership against the evidence map created for the current request.

This separation is important: validating the syntax of an ID does not by itself prove that the ID refers to evidence supplied for the current query.

---

## 5. Implementation

### 5.1 Files

The RAG implementation and focused tests are organized as follows:

| File | Responsibility |
|---|---|
| `app/rag/__init__.py` | Defines the RAG package |
| `app/rag/models.py` | Defines `GroundedAnswer` and `Citation` |
| `app/rag/context_builder.py` | Selects evidence within the context budget |
| `app/rag/prompt_builder.py` | Builds the grounded-answer prompt and counts its tokens |
| `app/rag/generator.py` | Sends a structured request through the existing runtime and validates the response |
| `app/rag/service.py` | Orchestrates retrieval, context construction, generation, and citation creation |
| `app/rag/exceptions.py` | Defines RAG-specific exceptions, including citation-validation errors |
| `tests/rag/test_models.py` | Tests answer and citation contracts |
| `tests/rag/test_context_builder.py` | Tests evidence selection and context boundaries |
| `tests/rag/test_prompt_builder.py` | Tests prompt construction and token-budget behavior |
| `tests/rag/test_generator.py` | Tests structured generation and generation failures |
| `tests/rag/test_service.py` | Tests end-to-end service orchestration with controlled components |

The implementation reuses existing application components, including the semantic retrieval service, embedding subsystem, ChromaDB adapter, `RuntimeInterface`, generation request/result schemas, and structured-output validation utilities.

### 5.2 Evidence and Token Budget

The context builder turns retrieved results into a bounded set of evidence items with request-scoped IDs. It considers the token budget rather than relying only on character count.

The notebook used a context window of 4096 tokens, a maximum generation allowance of 512 tokens, and a safety margin of 32 tokens:

```text
prompt_budget = num_ctx - max_new_tokens - safety_margin
prompt_budget = 4096 - 512 - 32
prompt_budget = 3552
```

A separate context-builder smoke check used the then-configured prompt budget of 3936 tokens. After prompt integration, the final-prompt check verified the rendered prompt using the configured tokenizer.

Observed final-prompt result:

```text
Prompt budget: 3936
Selected evidence: 1
Evidence IDs: ['E1']
Final prompt token count: 330
Within budget: True
```

The 330-token result is a measured prompt for that test input, not a general prompt-size guarantee. The final prompt check used a constructed retrieval result and the real token counter; it did not call ChromaDB or Ollama.

### 5.3 Prompt Construction

The prompt builder provides the model with:

- Instructions to answer from the supplied evidence.
- The expected structured answer format.
- The retrieved evidence, each with its request-scoped evidence ID.
- Guidance to return `insufficient_evidence` if the evidence does not support an answer.

Tests verify the prompt content and its token-boundary behavior. Those tests establish how the prompt is constructed; they do not prove that a live language model will always follow its instructions.

### 5.4 Structured Generation

The generator sends a structured generation request through the existing runtime interface and validates the returned response against the RAG response model.

The generator handles incomplete generation through the existing `IncompleteGenerationError` exception. Invalid structured output is treated as a failure and is not returned as a valid grounded answer.

### 5.5 Service Orchestration

The RAG service coordinates:

1. Retrieval for the query.
2. Evidence preparation and token-budget selection.
3. Grounded prompt construction.
4. Structured generation.
5. Grounded-answer validation.
6. Evidence-ID membership checking.
7. Citation construction from retrieval metadata.
8. Returning either a cited answer or an insufficient-evidence response.

Focused service tests use controlled retrieval and generation components to exercise the service behavior without requiring a live model for every test.

---

## 6. Focused Tests

### 6.1 Model Contract Tests

The user ran:

```text
python -m pytest tests/rag/test_models.py -q

28 passed in 0.53s
```

The tests cover valid answered and insufficient-evidence responses; status/evidence-list mismatches; blank answers; malformed and duplicate evidence IDs; invalid status values; missing and unexpected fields; and citation validation, including invalid IDs and empty source fields.

### 6.2 Context Builder Tests

The user ran:

```text
12 passed in 0.20s
```

These tests cover evidence selection and context-budget behavior, including boundary cases and blank retrieved chunk content.

### 6.3 Prompt Builder Tests

The user ran:

```text
14 passed in 0.04s
```

These tests cover grounded prompt construction, formatting of evidence, and prompt-budget checks. Prompt tests that include instruction-like evidence verify the assembled input; they do not test live-model resistance to prompt injection.

### 6.4 Generator Tests

The user ran:

```text
6 passed in 1.69s
```

The generator tests cover structured output validation and incomplete-generation behavior using controlled runtime responses.

### 6.5 Service Tests

The user ran:

```text
7 passed in 1.25s
```

The service tests cover the orchestration path, including valid answer/citation behavior, evidence-ID membership validation, empty evidence, and failure handling.

### 6.6 Focused RAG Suite

After adding missing explicit cases, the complete RAG test suite was run:

```text
python -m pytest tests/rag -q

70 passed in 1.47s
```

The added coverage included:

- A valid answer that cites one source.
- Missing citation fields.
- Blank retrieved chunk text.

---

## 7. Full Project Regression

After the RAG test additions, the user ran:

```text
python -m pytest tests -q

886 passed, 28 warnings in 73.42s
```

All 886 tests passed. The 28 warnings were ChromaDB deprecation warnings related to legacy embedding-function configuration. The warnings did not cause test failures.

No application or test code changed during the subsequent real-corpus generation experiments. Therefore, this result remains the recorded full-suite result for the implementation tested in this section.

---

## 8. Controlled Real-Corpus Experiments

### 8.1 Experiment Setup

The experiments used:

- The existing 228-record collection `hadota_chunks_e5_base_v1`.
- The local `intfloat/multilingual-e5-base` embedding model.
- The local Ollama model `qwen3.8:27b`.
- A 4096-token context window.
- `max_new_tokens=512`.
- `temperature=0.0`.
- A 120-second request timeout.
- `keep_alive=5m`.
- `think=False`.

The notebook initially could not import the `app` package because its working directory was not the project root. The notebook environment was corrected by adding the project root to `sys.path` and switching the working directory to the repository root. The subsequent setup cell loaded the configuration, embedding model, and existing ChromaDB collection.

### 8.2 English Question: Directly Answerable

**Question**

> How is max_new_tokens mapped to Ollama's generation options?

**Observed answer**

> The `max_new_tokens` field is mapped to Ollama's `num_predict` option.

**Evidence**

- `E1`
- `README_03_Local_Runtime_Engineering.md`
- `Local LLM Runtime Engineering > Project Components > Ollama Runtime Adapter > Generation Option Mapping`

**Generation metadata**

```text
Model: qwen3.8:27b
Done: True
Done reason: stop
Prompt tokens: 1694
Generated tokens: 55
Client latency: 19693.68 ms
```

This run returned a direct answer with a source citation that matched the documented mapping.

### 8.3 English Question: Multiple Retrieved Chunks

**Question**

> Explain both: (1) how ContextWindowManager calculates prompt_budget and selects conversation turns that fit, and (2) how ConversationService validates structured JSON before storing the assistant response. Cite the evidence for each part.

**Observed answer**

The answer gave the formula:

```text
prompt_budget = num_ctx - max_new_tokens - safety_margin
```

It described preserving the configured system message and latest user message, then selecting the most recent complete historical turns that fit. It also explained that structured output is parsed and validated before the assistant response is stored, and invalid output is treated as a failure.

**Evidence IDs**

```text
['E4', 'E2', 'E3']
```

The returned citations pointed to:

- `README_03_Local_Runtime_Engineering.md` — Context-Window Management.
- `README_05_end_to_end_local_ai_assistant.md` — Structured Response Flow.
- `README_04_prompt_construction_and_structured_output.md` — Conversation Service Integration.

**Generation metadata**

```text
Model: qwen3.8:27b
Done: True
Done reason: stop
Prompt tokens: 1335
Generated tokens: 187
Client latency: 32098.67 ms
```

This example required more than one source to answer both parts.

### 8.4 Question with No Meaningful Corpus Match

**Question**

> How does the water cycle move water through evaporation and condensation?

**Observed result**

```text
Status: insufficient_evidence
Answer: The provided evidence does not contain information about the water cycle, evaporation, or condensation.
Evidence IDs: []
Citations: []
```

**Generation metadata**

```text
Model: qwen3.8:27b
Done: True
Done reason: stop
Prompt tokens: 1177
Generated tokens: 48
Client latency: 11675.06 ms
```

This run demonstrated an explicit abstention for one unrelated question. It is not a statistical evaluation of abstention behavior across arbitrary queries.

### 8.5 Arabic Question with English Evidence

**Question**

> إزاي ContextWindowManager بيحسب prompt_budget وبيختار أدوار المحادثة اللي تفضل في السياق؟

**Observed result**

The model answered in Arabic, supplied the prompt-budget formula, described retaining the newest complete conversation turns that fit, and cited the context-window documentation.

**Evidence**

- `E1`
- `README_03_Local_Runtime_Engineering.md`
- `Local LLM Runtime Engineering > Project Components > Context-Window Management`

**Generation metadata**

```text
Model: qwen3.8:27b
Done: True
Done reason: stop
Prompt tokens: 1645
Generated tokens: 119
Client latency: 23666.97 ms
```

This was an Arabic query against English-language evidence; it was not a test against Arabic source documents.

### 8.6 Mixed-Language Question

**Question**

> Explain إزاي max_new_tokens maps to Ollama's num_predict option.

**Observed result**

The model answered in English that `max_new_tokens` maps to Ollama’s `num_predict` option. It returned citations to the generation-option mapping and configuration documentation.

**Evidence IDs**

```text
['E1', 'E2', 'E4']
```

**Generation metadata**

```text
Model: qwen3.8:27b
Done: True
Done reason: stop
Prompt tokens: 1737
Generated tokens: 137
Client latency: 22246.26 ms
```

The output also mentioned a default value of 16 based on recorded documentation. A source-code inspection found that this value is historical for the current application: `app/config.py` currently defines `max_new_tokens` with a default of 512.

---

## 9. No-Reindexing and Persistence Integrity

### 9.1 Instrumented Retrieval and Generation

A real request was run while instrumenting the query encoder, document batch encoder, vector query method, collection creation method, and collection count.

Observed result:

```text
Status: answered
Evidence IDs: ['E1']
Query text encoding calls: 1
Document batch encoding calls: 0
Vector query calls: 1
get_or_create_collection calls: 0
Collection count before: 228
Collection count after: 228
Generation completed: True
```

This confirms that the instrumented request encoded the query and queried the existing collection without document batch encoding or collection creation. The collection count remained unchanged.

### 9.2 Collection and Artifact Integrity

The read-only integrity check reported:

```text
Collection name: hadota_chunks_e5_base_v1
Collection records: 228
Source chunk IDs: 228
Stored chunk IDs: 228
Source, artifact, and collection IDs match: True
Collection metadata matches configuration: True
Configured distance metric: cosine
Stored HNSW distance space: cosine
Embedding artifact hash matches manifest: True
Source chunks hash matches manifest: True
Vectors exactly equal by chunk ID: False
Vectors close within 1e-7: True
Maximum absolute vector difference: 1.4901161193847656e-08
```

The IDs, collection configuration, and recorded hashes matched. Stored vectors were close to the artifact vectors within the configured tolerance, but were not bit-for-bit identical. The maximum observed absolute difference was approximately `1.49e-8`.

---

## 10. Configuration Discrepancy and Warnings

### 10.1 `max_new_tokens` Documentation Discrepancy

The current application configuration in `app/config.py` sets:

```python
max_new_tokens: int = Field(
    default=512,
    ge=1,
    le=512,
)
```

`README_03_Local_Runtime_Engineering.md` records 16 as the default. `README_05_end_to_end_local_ai_assistant.md` describes 16 as a value recorded during prior notebook work and says those values are historical observations. Therefore:

- The current application default is 512.
- The value 16 is a previously recorded value, not the current default.
- The README_03 configuration table is stale relative to the current code and should be updated in a documentation maintenance pass.

### 10.2 Deprecation Warnings

The notebook run showed a Sentence Transformers `FutureWarning` at `app/embeddings/model.py:63`:

```text
get_sentence_embedding_dimension() has been renamed to get_embedding_dimension()
```

The model still loaded and the experiments completed.

The full project test run reported 28 ChromaDB deprecation warnings concerning legacy embedding-function configuration. All tests passed.

---

## 11. Results and Interpretation

The implementation passed the recorded focused and full project test suites. The real-corpus experiments showed the expected behavior in the tested cases:

- English questions returned relevant answers with source citations.
- A multi-part question used multiple pieces of evidence.
- An Arabic query retrieved English evidence and received an Arabic response.
- A mixed-language query returned a supported answer.
- One unrelated query produced an `insufficient_evidence` response without citations.
- An instrumented generation request reused the existing collection without document embedding generation or collection creation.

The integrity check confirms that the collection and artifacts refer to the same chunk IDs and configuration. Vector values were numerically close within tolerance rather than exactly equal.

These results support the behavior observed in this project state. They do not establish broad model quality, calibrated abstention, citation entailment, or adversarial prompt-injection resistance.

---

## 12. Known Limitations and Future Evaluation

1. **Small corpus:** The inspected knowledge base contains 228 chunks from six Markdown documents.
2. **English-only source content:** Arabic and mixed-language queries were evaluated against English source documents; Arabic-document retrieval was not evaluated.
3. **Small manual query set:** Five controlled examples are observations, not a benchmark or statistical evaluation.
4. **Citation faithfulness:** The system validates citation structure and evidence-ID membership, but the experiments do not prove that every cited chunk entails every statement in every answer.
5. **Prompt injection:** Unit tests inspect prompt construction. Live resistance to instruction-like content in retrieved passages was not established.
6. **Abstention calibration:** One unrelated question returned `insufficient_evidence`; more weak-match and no-match cases are needed.
7. **Latency:** Recorded client latencies are single-request observations, not performance guarantees or load-test results.
8. **Vector equality:** The artifact and stored vectors differed slightly, although they were within `1e-7` tolerance.
9. **Maintenance warnings:** The embedding-dimension method and ChromaDB legacy configuration warnings remain follow-up maintenance items.
10. **Configuration docs:** README_03’s `max_new_tokens=16` entry conflicts with the current code default of 512.

---

## 13. Technical References

- [Multilingual E5 model card and usage guidance](https://huggingface.co/intfloat/multilingual-e5-base/blob/main/README.md) — query and passage prefixes, multilingual inputs, and model limitations.
- [ChromaDB collection query API](https://github.com/chroma-core/chroma/blob/main/chromadb/api/models/Collection.py) — nearest-neighbor queries using embeddings and requested result fields.
- [Sentence Transformers `SentenceTransformer` API](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html) — encoding, device selection, NumPy output, and normalization options.
- [Pydantic JSON Schema documentation](https://pydantic.dev/docs/validation/latest/concepts/json_schema/) — JSON Schema generation from Pydantic models.
- [Ollama structured outputs](https://github.com/ollama/ollama/blob/main/docs/capabilities/structured-outputs.mdx) — generation constrained by JSON or JSON Schema.
- [pytest command-line usage](https://pytest.org/en/stable/how-to/usage.html) — running and selecting tests.