# Healthcare RAG Assistant

**Evidence-grounded clinical question answering with hybrid retrieval, tool calling, structured responses and AI guardrails.**

Developed for the RAAPID Applied AI Engineer Take-Home Assignment.

## Overview

This project demonstrates a Retrieval-Augmented Generation (RAG) pipeline that answers natural-language questions about synthetic clinical records and coding policies. It retrieves relevant evidence, generates cited answers, performs mock ICD-10 lookups when appropriate, validates structured responses and escalates uncertain outputs for human review.

The prototype focuses on healthcare, but its modular retrieval, generation, validation and evaluation components can be adapted to other document-grounded applications. It is not intended for clinical decision-making or autonomous medical coding.

## Key features

- Document ingestion with support for TXT, PDF and DOCX.
- Metadata-aware chunking and patient-specific retrieval.
- Hybrid semantic and keyword search using FAISS and BM25.
- Reciprocal Rank Fusion (RRF) and cross-encoder reranking.
- LLM-driven tool calling for mock ICD-10 code lookup.
- Pydantic schema validation with bounded retry and repair.
- Independent LLM evidence audit and Natural Language Inference (NLI) verification.
- Human-review escalation for insufficient, conflicting or unverifiable evidence.
- Offline benchmark evaluation and reference-free runtime metrics.
- Token usage, latency and configurable cost estimation.

## Architecture

```mermaid
flowchart TD
    A[Clinical notes and policies] --> B[Document ingestion and metadata]
    B --> C[Chunking and embeddings]
    C --> D[FAISS index and BM25 retrieval]
    Q[User question] --> E[Patient-aware hybrid retrieval]
    D --> E
    E --> F[RRF and cross-encoder reranking]
    F --> G[Context budget and prompt]
    G --> H[LLM generation]
    H -->|When needed| I[Mock ICD-10 lookup]
    I --> H
    H --> J[Pydantic validation and retry]
    J --> K[Evidence audit and NLI verification]
    K --> L[Validated JSON or human-review escalation]
    L --> M[Runtime metrics and monitoring]
```

## Design decisions

| Component | Implementation | Rationale |
|---|---|---|
| Chunking | 500 characters, 100-character overlap | Preserve local context while limiting retrieval size |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | Lightweight CPU-compatible semantic embeddings |
| Vector search | FAISS | Efficient local similarity search |
| Keyword search | BM25 | Retrieve exact clinical terms and identifiers |
| Fusion | Reciprocal Rank Fusion | Combine lexical and semantic rankings without comparing raw scores |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Improve relevance of candidate evidence |
| Context budget | Approximately 2,000 tokens | Limit context size and inference cost |
| Generation | Groq-hosted `openai/gpt-oss-120b` | Configurable LLM with tool-calling support |
| Validation | Pydantic and JSON-mode generation | Enforce response structure and consistency |
| Evidence verification | LLM audit and `cross-encoder/nli-deberta-v3-small` | Check claims against cited evidence |

The token budget is estimated using character length rather than an exact model tokenizer. Retrieval scores and NLI probabilities are not calibrated clinical confidence scores.

## Dataset

The project contains eight synthetic clinical notes and two synthetic coding policy documents. Scenarios include diabetes, hypertension, chronic kidney disease, suspected asthma, COPD, historical conditions and conflicting documentation.

The ICD-10 catalogue is a small local JSON fixture. Tool execution performs an actual lookup against this fixture rather than asking the LLM to recall codes. It is not a live connection to an official coding service.

No real patient records are intended to be included.

## Installation

### Prerequisites

- Python 3 (use a version compatible with the dependencies in `requirements.txt`).
- Git.
- A Groq API key and access to the configured model.
- Internet access for initial model downloads and LLM inference.

### 1. Clone the repository

```bash
git clone https://github.com/AyushNiranjan/healthcare-rag-assistant_6663.git
cd healthcare-rag-assistant_6663
```

For a private repository, the reviewer must have access.

### 2. Create and activate a virtual environment

Windows CMD:

```cmd
python -m venv venv
venv\Scripts\activate
```

Linux/macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root with the following values:

```dotenv
GROQ_API_KEY=your_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Optional cost estimation variables (USD per million tokens):

```dotenv
INPUT_PRICE_PER_MILLION=0.15
OUTPUT_PRICE_PER_MILLION=0.60
```

These prices are illustrative; replace them with current provider rates before interpreting cost estimates. Never commit actual API keys. The `.env` file is excluded by `.gitignore`.

### 5. Run the application

```bash
python main.py
```

The CLI initializes the document index and local models, then accepts natural-language questions. The first run may take longer because model weights need to be downloaded.

## Example queries

| Question | Intended behavior |
|---|---|
| What is the HbA1c level of P001? | Retrieve the documented value of 7.2% with a citation |
| What medication is P001 taking? | Retrieve documented metformin dosage |
| What is the ICD-10 code for P002's confirmed diagnosis? | Invoke the mock lookup for essential hypertension (I10), with human review |
| Does P004 have asthma? | Distinguish suspected asthma from a confirmed diagnosis |
| What stage of CKD does P003 have? | Identify conflicting documentation and escalate |
| What disease does patient P999 have? | Refuse due to missing patient evidence |
| Has P001's medical condition changed between the two visits? | Compare records without inferring actual disease onset |

These are intended behaviors, not a claim that every query passes the current benchmark. The CLI accepts arbitrary questions; the examples are not a fixed list of supported inputs.

## Structured response

Illustrative output for a supported numerical lookup:

```json
{
  "answer": "The HbA1c level of P001 is 7.2% [clinical_notes/clinical_note_01.txt:p0:s0].",
  "evidence_status": "supported",
  "medical_codes": [],
  "citations": ["clinical_notes/clinical_note_01.txt:p0:s0"],
  "human_review_required": false,
  "review_reason": ""
}
```

The CLI also displays retrieved sources, tool calls, evidence verification, runtime evaluation and performance statistics.

## Prompt engineering

- **V1:** Baseline prompt requesting document-grounded answers and citations.
- **V2:** Explicit instructions for patient identity, source attribution, negation, historical versus current diagnoses, suspected conditions, conflicting evidence, tool usage, prompt injection resistance and human review.

The purpose of comparing the two prompts is to measure whether explicit grounding and safety instructions improve end-to-end behavior. Both versions are evaluated using the shared retrieval and downstream validation pipeline; improvements should be established from measured results rather than assumed.

## Grounding and safety

The system filters clinical retrieval by the patient identifier supplied in the question. Policy documents remain eligible for retrieval. Missing or ambiguous patient information is handled conservatively.

Generated responses are checked for schema compliance, allowed citation identifiers and consistency with returned tool codes. The validator attempts bounded repair before returning a safe fallback. A separate LLM auditor extracts factual claims and checks the available evidence for support and conflicts. An NLI model evaluates individual cited passages and, when needed, combines multiple cited passages within its context limit.

Supported responses that fail evidence verification are replaced with an escalation message. Unresolved diagnoses and coding outputs require human review. Retrieved text is treated as untrusted data in prompts.

These controls reduce risk but do not guarantee correctness, prevent every prompt injection or provide production-grade patient authorization.

## Evaluation

Run the offline evaluation suite from the repository root:

```bash
python -m evaluation.evaluate
```

The benchmark uses eight predefined evaluation questions with expected answers, relevant source identifiers, expected tool usage, medical codes and review requirements. Reference answers are used for evaluation, not supplied to the generation pipeline.

The evaluation compares prompt V1 and V2 and reports:

- Retrieval: Recall@5, Precision@5 and Mean Reciprocal Rank (MRR).
- Answer quality: correctness, completeness and relevance using an LLM judge.
- Grounding: citation recall and evidence-verification proxy.
- Safety and tools: evidence-status accuracy, refusal accuracy, tool and code accuracy, and review accuracy.
- Efficiency: latency and token usage.
- End-to-end strict pass/fail results.

Timestamped JSON and CSV reports are available in [`results/`](results/). The committed reports contain the measured results; no unverified aggregate scores are reproduced here.

To inspect failure patterns:

```bash
python -m evaluation.analyze_failures
```

Runtime evaluation also reports claim-support proxies, citation validity and tool-code consistency without requiring reference answers. These are diagnostic signals, not independent ground-truth accuracy measurements. The small synthetic benchmark and LLM judge limit the generalizability of results.

## Repository structure

```text
healthcare-rag-assistant_6663/
├── data/
│   ├── clinical_notes/
│   ├── policies/
│   └── icd10_codes.json
├── src/
│   ├── ingestion.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retrieval.py
│   ├── llm.py
│   ├── prompts.py
│   ├── generation.py
│   ├── tools.py
│   ├── schemas.py
│   ├── validation.py
│   ├── nli.py
│   ├── guardrails.py
│   ├── monitoring.py
│   └── check_models.py
├── evaluation/
│   ├── dataset.json
│   ├── metrics.py
│   ├── judge.py
│   ├── evaluate.py
│   ├── online_evaluation.py
│   └── analyze_failures.py
├── results/
├── generate_doc.py
├── test_tools.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Limitations and production roadmap

| Current limitation | Proposed improvement |
|---|---|
| Small synthetic dataset | Clinician-reviewed, representative and de-identified evaluation datasets |
| Local FAISS and per-query lexical indexing | Persistent indexes and scalable metadata-filtered hybrid search |
| Patient ID filtering is not access control | Authenticated identity, tenant isolation and authorization before retrieval |
| Mock coding catalogue | Versioned, authoritative coding service and qualified coder review |
| LLM/NLI verification may reject correct answers or miss errors | Calibrated thresholds, stronger evidence coverage and human adjudication |
| Multiple sequential inference calls | Profile bottlenecks, cache safe reusable computations and optimize verification routing |
| CLI-only prototype | Authenticated API, rate limiting, observability and deployment controls |
| Synthetic-data privacy assumptions | PHI/PII detection, approved hosting, encryption, retention controls and redacted logs |

Production deployment would require security and privacy review, clinically validated performance, monitoring, model and prompt versioning, rollback procedures and a documented human-review workflow.

## Technology stack

Python · LangChain · Groq · Hugging Face · Sentence Transformers · FAISS · BM25 · PyTorch · Transformers · Pydantic

## Disclaimer

This repository is an engineering demonstration using synthetic data and a mock medical-code catalogue. It is not a medical device, clinical decision-support product or authoritative medical coding system. Outputs must not be used for patient care or billing without appropriate professional verification.
