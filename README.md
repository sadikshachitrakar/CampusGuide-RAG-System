# CampusGuide Agentic Assistant

CampusGuide Agentic Assistant is a production-oriented upgrade of the original CampusGuide RAG project. It turns a single-step retrieval workflow into a routed assistant that can search campus documents, look up structured campus data, calculate deadline timing, verify evidence strength, and return a safe fallback when the available sources are not enough.

## Main capabilities

- Persistent ChromaDB index using `sentence-transformers/all-mpnet-base-v2`
- Multi-source ingestion for PDF, DOCX, TXT, and web pages
- Structured lookup for offices, programs, and deadlines
- LangGraph workflow with routing, tool use, context grading, query rewrite, answer generation, verification, and escalation
- MCP server exposing the same campus tools to MCP-compatible clients
- FastAPI endpoint for local or deployed use
- Streamlit demo client
- Evaluation script comparing routed answers against a small QA set
- Docker and docker-compose setup
- Tests for tools, retrieval behavior, and graph execution

## Architecture

```text
User question
    |
FastAPI or CLI
    |
LangGraph workflow
    |
Router
    |
Tool selection
    |--------------------|--------------------|
Document search      Office lookup       Deadline lookup
ChromaDB             CSV data            CSV data + calculator
    |--------------------|--------------------|
    |
Context grading
    |
Rewrite and retry if weak
    |
Answer generation
    |
Grounding verification
    |
Final answer or escalation
```

## Project structure

```text
app/
  api.py
  demo_client.py
data/
  raw/
  structured/
  eval/
docs/
src/
  campusguide/
    config.py
    ingestion.py
    vectorstore.py
    retriever.py
    llm.py
    prompts.py
    tools.py
    schemas.py
    graph.py
    evaluation.py
    mcp_client.py
  mcp_server.py
tests/
build_index.py
run_agent.py
evaluate_agent.py
requirements.txt
Dockerfile
docker-compose.yml
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

For local testing without an API key, keep:

```bash
LLM_PROVIDER=local
```

For model-backed responses, set:

```bash
LLM_PROVIDER=openai
OPENAI_API_KEY=your_key_here
MODEL_NAME=gpt-4o-mini
```

## Add source documents

Place source files in:

```text
data/raw/
```

Supported formats:

- `.pdf`
- `.docx`
- `.txt`

The default web URL list is in `build_index.py`.

## Build the vector index

```bash
python build_index.py
```

This creates a persistent ChromaDB index under:

```text
chroma_db/
```

## Run from CLI

```bash
python run_agent.py
```

Example questions:

```text
What are the core courses required for the Data Science program?
What are the Bursar Office hours?
When is the add/drop deadline?
How many days until the add/drop deadline?
What are the project requirements for the NLP course?
```

## Run API

```bash
uvicorn app.api:app --reload
```

Test:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the core courses required for Data Science?"}'
```

## Run Streamlit demo

```bash
streamlit run app/demo_client.py
```

## Run MCP server

```bash
python src/mcp_server.py
```

## Run evaluation

```bash
python evaluate_agent.py
```

Output:

```text
agentic_evaluation.csv
```

## Run tests

```bash
pytest
```

## Docker

```bash
docker compose up --build
```

API URL:

```text
http://localhost:8000
```

## Reliability design

The assistant is designed to avoid unsupported answers. If document retrieval or structured lookup does not produce enough evidence, the graph retries with a rewritten query. If evidence is still weak, it returns a fallback instead of guessing.

## Resume bullet

Re-architected CampusGuide from a single-step RAG system into an agentic university assistant using LangGraph, tool-calling, and MCP; added document retrieval, structured office/deadline lookup, date calculation, retrieval grading, query rewrite, grounding verification, evaluation, FastAPI, and Docker deployment.
