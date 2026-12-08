# IntelliSupport — Hybrid RAG Customer Support API

[![Author](https://img.shields.io/badge/GitHub-Avijit2103-181717?style=flat&logo=github)](https://github.com/Avijit2103)
![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-009688?style=flat&logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-4169E1?style=flat&logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat&logo=docker&logoColor=white)

**Personal portfolio project by [Avijit2103](https://github.com/Avijit2103)**

I built IntelliSupport to practice **end-to-end RAG**: document ingestion, vector indexing, hybrid retrieval (dense + sparse), and LLM answers grounded in retrieved context—with optional LLM-as-judge evaluation and user feedback.

The knowledge base targets a fictional B2B SaaS (**Nexora**) so the pipeline stays realistic without using real customer data.

**Tech stack:** Python · FastAPI · PostgreSQL + pgvector · OpenAI APIs · BM25 · Docker Compose · pytest

---

## Highlights

- **Hybrid search** — pgvector cosine similarity blended with BM25, plus Jaccard reranking
- **Intent classification** — structured LLM JSON labels for support analytics and tone
- **Grounded generation** — prompts constrain answers to retrieved chunks; clarification fallback when retrieval is empty
- **Mock mode** — set `MOCK_OPENAI=true` to run the full pipeline without API credits
- **Raw SQL** — psycopg2 + direct queries (no ORM) for full control over vector search

---

## 1. System Architecture

```
        +--------------------------------------------------------+
        |                     Customer Query                     |
        +---------------------------+----------------------------+
                                    |
                                    v
                      +-------------+-------------+
                      |  IntentClassifier (LLM)   | ---> (Intent + Confidence)
                      +-------------+-------------+
                                    |
                                    v
                       +------------+------------+
                       |    OpenAI Embedder      | ---> (1536-dim Embedding)
                       +------------+------------+
                                    |
                                    v
              +---------------------+---------------------+
              |                                           |
              v                                           v
 +------------+------------+                 +------------+------------+
 |   pgvector Dense Search  |                 |    BM25 Sparse Search   |
 +------------+------------+                 +------------+------------+
              |                                           |
              +---------------------+---------------------+
                                    |
                                    v
                      +-------------+-------------+
                      |    Hybrid Retriever       |
                      |  - Alpha Normalization    |
                      |  - Jaccard Reranking      |
                      +-------------+-------------+
                                    |
                                    v (Retrieved Chunks)
                      +-------------+-------------+
                      |    PromptBuilder &        |
                      |    ResponseGenerator      | ---> Generated Response (Grounded)
                      +-------------+-------------+
                                    |
                                    v
                      +-------------+-------------+
                      |  LLM-as-a-Judge Evaluation | ---> (Faithfulness & Relevance)
                      +---------------------------+
```

---

## 2. Directory Structure

```
intellisupport/
├── ingestion/
│   ├── loader.py            # Document validator and database upsert manager
│   ├── chunker.py           # Word sliding-window document chunking utility
│   └── embedder.py          # OpenAI text embeddings generator
├── retrieval/
│   ├── vector_store.py      # pgvector cosine similarity dense search
│   ├── bm25_retriever.py    # BM25 sparse keyword-overlap search
│   └── hybrid_retriever.py  # Normalized score blending & Jaccard reranking
├── generation/
│   ├── prompt_builder.py    # Context layout prompt constructor
│   └── response_generator.py # OpenAI completions handler with fallback
├── classification/
│   └── intent_classifier.py # Structured OpenAI JSON intent classifier
├── evaluation/
│   ├── faithfulness.py      # Fact-checking judge evaluator
│   ├── relevance.py         # Search relevance judge evaluator
│   └── evaluator.py         # Pipeline benchmark coordinator
├── feedback/
│   └── feedback_store.py    # Customer star rating logger
├── api/
│   ├── main.py              # FastAPI server hosting API endpoints
│   └── schemas.py           # Pydantic models
├── database/
│   └── migrations/
│       └── 001_initial.sql  # Database schema tables
├── tests/
│   ├── test_ingestion.py
│   ├── test_retrieval.py
│   ├── test_generation.py
│   └── test_evaluation.py
├── config.py                # Pydantic Settings configuration loader
├── requirements.txt
└── README.md
```

---

## 3. Setup and Installation

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installed and running
- An OpenAI API key (or use `MOCK_OPENAI=true` for local demos)

### Step 1: Environment settings

1. Copy the example env file:
   ```cmd
   copy .env.example .env
   ```
2. Edit `.env` and set your key (never commit this file):
   ```env
   OPENAI_API_KEY=sk-proj-xxxx...
   ```

### Step 2: Launch services (Docker Compose)

```cmd
docker compose up --build -d
```

### Step 3: Migrate and seed the database

```cmd
docker exec -it intellisupport_api python -m database.seed
```

---

## 4. Running the API

```cmd
docker compose up -d
```

Example query:

```cmd
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d "{\"query\": \"How do I connect Nexora to Slack?\", \"top_k\": 5}"
```

Interactive docs: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 5. Running the test suite

```cmd
docker exec -it intellisupport_api python -m pytest
```

---

## 6. Evaluation results

Benchmark suite (`BENCHMARK_TEST_CASES`) on this codebase:

| Metric | Achieved Score | Threshold | Status |
| :--- | :--- | :--- | :--- |
| **Retrieval Hit Rate** | **1.00 (100%)** | ≥ 0.60 | **Passed** |
| **Intent Accuracy** | **0.88 (88%)** | ≥ 0.75 | **Passed** |
| **Avg Faithfulness** | **1.00 (100%)** | ≥ 0.60 | **Passed** |
| **Avg Relevance** | **1.00 (100%)** | ≥ 0.60 | **Passed** |

---

## 7. Design decisions

1. **Raw SQL & native pgvector cosine search** — Direct `psycopg2` queries; similarity via `1.0 - (embedding <=> query_vector)`.
2. **Offline mock mode** — `MOCK_OPENAI=true` uses deterministic hashed embeddings and mocked LLM outputs for free end-to-end testing.
3. **FastAPI lifespan** — DB pool and shared LLM clients live in `app.state` to avoid per-request setup cost.
4. **Graceful startup without migrations** — BM25 index rebuild tolerates missing tables so the API container does not crash on first boot.

---

## About this repository

This is my personal learning and portfolio project. You are welcome to clone it, run it locally, and adapt it for your own experiments.

**Author:** [Avijit2103](https://github.com/Avijit2103)

---

## License

MIT — use and modify freely; attribution appreciated.