# CampusGuide: A RAG-Powered University Information Helper

## Project Overview
This project implements a **Retrieval-Augmented Generation (RAG)** system designed to answer academic questions related to **university courses, syllabi, program requirements, and admission policies**, with a specific focus on the **University of New Haven**. 

The pipeline integrates **LangChain**, **ChromaDB**, and multiple open‑source **Large Language Models (LLMs)** to perform context retrieval, answer generation, and automated evaluation using semantic and model-based metrics.

---

## Features
- **Multi‑Source Data Loading**  
  Ingests data from:
  - Web URLs
  - PDF syllabus
  - DOCX admission documents
  - TXT office‑hour files

- **Vector Database**  
  Uses **ChromaDB** powered by `sentence-transformers/all-mpnet-base-v2` embeddings.

- **Quantized LLM Inference**  
  Runs efficient **4‑bit quantized** versions of modern LLMs via `bitsandbytes` and `accelerate`.

- **Multi‑Model Comparison**  
  Generates responses using:
  1. **Llama‑3‑8B‑Instruct**
  2. **Mistral‑7B‑Instruct‑v0.3**
  3. **Phi‑3‑Mini‑4k‑Instruct**

- **Automated Evaluation System**
  Measures:
  - *Factual Accuracy* → cosine similarity with ground truth
  - *Hallucination Rate* → PatronusAI evaluator
  - *Course Alignment* → checks if essential course‑related facts are preserved

---

## Models Used
| Model | Type | Quantization | Purpose |
|-------|------|--------------|----------|
| **Llama‑3‑8B‑Instruct** | Generator | 4‑bit (NF4) | Instruction‑following, reasoning |
| **Mistral‑7B‑Instruct‑v0.3** | Generator | 4‑bit (NF4) | High‑efficiency generation |
| **Phi‑3‑Mini‑4k‑Instruct** | Generator | Float16 | Lightweight model for fast inference |
| **all‑mpnet‑base‑v2** | Embedding | N/A | Vector embeddings |
| **Patronus‑Lynx‑8B** | Evaluator | bfloat16 | Hallucination detection |

---

## Prerequisites
This project is optimized for **Google Colab** using a GPU runtime (A100 or T4 recommended).

### Required Dependencies
- `langchain`, `langchain-core`, `langchain-community`, `langchain-huggingface`, `langchain-chroma`
- `torch`, `transformers`, `accelerate`, `bitsandbytes`
- `pypdf`, `docx2txt`, `unstructured`, `beautifulsoup4`
- `sentence-transformers`, `bert-score`, `pandas`
- `rank_bm25`, `google-generativeai`, `genai`

### Installation
```bash
pip install langchain langchain-core langchain-community langchain-huggingface langchain-chroma unstructured sentence-transformers
pip install torch transformers accelerate bitsandbytes beautifulsoup4
pip install pypdf docx2txt rank_bm25 genai google-generativeai bert-score pandas
```

---

## Dataset
Documents are sourced from **Google Drive** and curated **Web URLs**.

### Document Types
- Course Syllabi (PDF)
- Admission Info (DOCX)
- Office Hours (TXT)
- Course Catalog Pages (Web)

### Dataset Directory
```
data/
```

---

## System Workflow
### 1. Data Loading
All local and online documents are loaded using LangChain's document loaders.

### 2. Text Chunking
- Chunk size: **1000 characters**
- Overlap: **250 characters**
- Method: **RecursiveCharacterTextSplitter**

### 3. Vector Indexing
Chunks are embedded using `all-mpnet-base-v2` and stored in **ChromaDB**.

### 4. Retrieval
For every query, the system retrieves the **top 5 semantically relevant chunks**.

### 5. Response Generation
Each LLM uses its specific formatting:
- **Llama‑3:** `<|begin_of_text|>`
- **Mistral:** `[INST] ... [/INST]`
- **Phi‑3:** `<|user|>` / `<|assistant|>`

Retrieved context + query → passed into the LLM for answer generation.

### 6. Automated Evaluation
The system evaluates performance on **10 Ground‑Truth QA pairs** across all three models.

Results are saved to:
```
evaluation.csv
```

---

## Evaluation Metrics
### 1. Factual Accuracy
- Embeddings: `all-MiniLM-L6-v2`
- Metric: cosine similarity between generated and ground‑truth responses

### 2. Hallucination Detection
- Evaluator: **PatronusAI Llama‑3‑based hallucination detector**
- Output: Hallucination Score (`PASS` = grounded, `FAIL` = hallucination)

### 3. Course Alignment
Checks whether essential facts about the course appear in the generated answer.
- Output: Course Alignment Score (`CORRECT` / `INCORRECT`)

---

## Output Format
The exported `evaluation.csv` contains:

| Column | Description |
|--------|-------------|
| Question | The original query |
| Gold Answer | Ground‑truth validated answer |
| `[Model]_predicted` | Generated response |
| `[Model]_factual_acc` | Cosine similarity score |
| `[Model]_hallucination` | Hallucination Score (PASS/FAIL) |
| `[Model]_course_align` | Course Alignment Score (Correct/Incorrect) |

---

## Tech Stack
- Python
- LangChain
- Hugging Face Transformers
- ChromaDB
- PatronusAI Evaluator Models
- SentenceTransformers
- Pandas

---

## Project Structure

```
CampusGuide-RAG-System/
├── src/
│   └── main.py                    # Main RAG pipeline implementation
├── notebooks/
│   ├── main.ipynb                 # Main notebook with full pipeline
│   └── evaluation_visualization.ipynb  # Evaluation results visualization
├── data/                          # University documents and datasets
├── evaluation.csv                 # Evaluation results
└── README.md
```

## Usage

Run the main script:
```bash
python src/main.py
```

Or use the Jupyter notebooks:
```bash
jupyter notebook notebooks/main.ipynb
jupyter notebook notebooks/evaluation_visualization.ipynb
```

