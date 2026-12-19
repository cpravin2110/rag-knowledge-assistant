# RAG Knowledge Assistant

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![LangGraph](https://img.shields.io/badge/LangGraph-workflow-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-ff4b4b)

Ask questions about your PDFs and get answers **with file and page citations**. The assistant combines keyword and semantic search, reranks the results, and answers only from the retrieved text. If the answer isn't in the documents, it says so instead of guessing.

**🔗 Live demo:** https://rag-knowledge-assistant-pravin-chavan.streamlit.app/
(Upload a PDF in the sidebar first. The app may take a minute to wake up if nobody has used it recently.)

---

## Demo

<!-- Screenshot 1: replace PASTE_IMAGE_LINK_1_HERE with your link (an answer with the Sources box open) -->
![Answer with cited sources](https://github.com/cpravin2110/rag-knowledge-assistant/blob/207064b03a5aa1aa360632876bc7fc40461ea496/evaluation/Screenshot%202026-12-19%20221244.png)

<!-- Screenshot 2: replace PASTE_IMAGE_LINK_2_HERE with your link (a follow-up question or the "Not found" case) -->
![Follow-up question and not-found handling](https://github.com/cpravin2110/rag-knowledge-assistant/blob/207064b03a5aa1aa360632876bc7fc40461ea496/evaluation/Screenshot%202026-12-19%20215714.png)

---

## Why this project

A plain "chat with your PDF" app retrieves text by meaning alone, which often misses exact names, numbers and codes. This project improves on that baseline and **measures** the improvement:

- **Hybrid retrieval:** BM25 keyword search plus dense (semantic) search, merged with Reciprocal Rank Fusion.
- **Reranking:** a cross-encoder re-scores the candidates and keeps the best five.
- **LangGraph workflow:** rewrite follow-up question, retrieve, rerank, generate.
- **Grounded answers:** answers cite their sources, and the assistant replies "Not found in the documents" when the context doesn't contain the answer.
- **Evaluation:** a 45-question benchmark compares the retrieval setups (results below).

## Features

- Upload one or more PDFs; each page keeps its file name and page number
- Cited answers (`[1] file.pdf · page 12`), showing only the sources the answer actually used
- Follow-up questions that work ("which one has more records?" becomes a complete question using the chat history)
- Re-uploading a file replaces its old chunks instead of creating duplicates
- FastAPI backend with `/upload`, `/chat` and `/history` endpoints
- Streamlit chat interface
- Runs fully free: local embeddings, Gemini free tier, Chroma on disk

## How it works

**1. Ingestion (when you upload a PDF)**

```mermaid
flowchart LR
    P["PDF upload"] --> L["Load pages<br/>keep file name + page number"]
    L --> C["Split into chunks<br/>1000 characters, 200 overlap"]
    C --> E["Embed locally<br/>bge-small"]
    E --> V[("Chroma vector store")]
```

**2. Answering (when you ask a question)**

```mermaid
flowchart LR
    Q["Question + chat history"] --> R["Rewrite into a standalone question"]
    R --> D["Dense search<br/>Chroma"]
    R --> B["BM25 keyword search"]
    D --> F["Merge with RRF<br/>remove duplicates"]
    B --> F
    F --> X["Cross-encoder rerank<br/>20 candidates to top 5"]
    X --> G["Gemini answers from the context only"]
    G --> A["Answer + cited sources"]
```

1. **Rewrite:** with chat history, the question is turned into a standalone question (last 6 messages used).
2. **Retrieve:** dense search and BM25 each return 20 candidates. Reciprocal Rank Fusion merges the two ranked lists and removes duplicates.
3. **Rerank:** a cross-encoder reads the question together with each candidate and keeps the best 5.
4. **Generate:** Gemini answers using only those chunks and cites them as `[1]`, `[2]`. If the answer is not in the context, it replies "Not found in the documents." and no sources are shown.

## Evaluation

I measured **retrieval quality** on 45 questions over 3 documents (a company quarterly filing, a university syllabus and a government health policy).

**How the test was built**
- An LLM wrote one question per randomly sampled chunk. Half were paraphrased (no words reused from the passage) and half contain an exact term (a name, number or code).
- Questions were filtered automatically: ones that referred to "this document" or "the passage" were rejected, and so were answer phrases that were copied from the question or appeared in more than 2 chunks.
- **A hit** means one of the top 5 chunks comes from the right file and contains the answer phrase. **MRR** measures how high the right chunk ranks (1.0 means always first).

| Method | Hit@5 | MRR | Paraphrase Hit@5 | Exact-term Hit@5 |
|---|---|---|---|---|
| Dense only | 73% | 0.63 | 65% | 82% |
| Hybrid (BM25 + dense) | 73% | 0.63 | 61% | 86% |
| Hybrid, 20 candidates | 76% | 0.66 | 57% | 95% |
| Hybrid + rerank (bge-reranker-base) | 80% | 0.69 | 61% | 100% |
| **Hybrid + rerank (MiniLM)** | **84%** | **0.74** | **70%** | **100%** |

**Reading the results honestly**
- Hybrid search plus reranking beat dense-only search: Hit@5 went from 73% to 84% (5 more questions out of 45), and exact-term questions went from 82% to 100%.
- 45 questions is a small sample, and one question moves a score by about 2 points. The two rerankers (80% vs 84%) should be read as roughly equal.
- Exact-term questions contain words from the source text, which favors keyword search.
- This measures retrieval only. It does not measure whether the final answer is correct.
- The live demo uses the smaller MiniLM reranker because it fits the free hosting memory.

**Reproduce it**

```bash
# put 2-3 text-based PDFs in evaluation/docs/ first
export CHROMA_DB_PATH=./chroma_eval      # PowerShell: $env:CHROMA_DB_PATH="./chroma_eval"
python -m evaluation.ingest              # load the PDFs into a separate test database
python -m evaluation.generate_questions  # generate and filter questions
python -m evaluation.run_eval            # print the comparison table
```

The questions and the latest results are saved in `evaluation/questions.jsonl` and `evaluation/results.md`. The test PDFs are not included in this repo.

## Tech stack

| Layer | Tools |
|---|---|
| Language | Python 3.11 |
| Backend | FastAPI, Pydantic |
| Frontend | Streamlit |
| Orchestration | LangGraph, LangChain |
| Vector store | Chroma |
| Keyword search | rank-bm25 |
| Embeddings | `BAAI/bge-small-en-v1.5` (local, CPU) |
| Reranker | `BAAI/bge-reranker-base` locally, `ms-marco-MiniLM-L-6-v2` on the demo host |
| LLM | Google Gemini (free tier) |
| PDF parsing | PyMuPDF |

## Project structure

```
rag-knowledge-assistant/
├── streamlit_app.py            # Streamlit UI (also starts FastAPI when no backend is running)
├── app/
│   ├── main.py                 # FastAPI app
│   ├── api/                    # upload, chat and history routes
│   ├── core/                   # settings, logger, prompts
│   ├── graph/                  # LangGraph state, nodes and workflow
│   ├── rag/
│   │   ├── ingestion/          # PDF loader and text splitter
│   │   ├── embeddings/         # local embedding model
│   │   ├── vectorstores/       # Chroma wrapper
│   │   ├── retrieval/          # BM25 and hybrid retrieval (RRF)
│   │   ├── reranker/           # cross-encoder reranker
│   │   └── generation/         # Gemini answer chain with citations
│   ├── schemas/                # Pydantic request/response models
│   └── services/               # upload, chat and history logic
├── evaluation/                 # test database loader, question generator, benchmark, results
├── requirements.txt
└── .env.example
```

## Run it locally

**Requirements:** Python 3.11 and a free [Gemini API key](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/cpravin2110/rag-knowledge-assistant.git
cd rag-knowledge-assistant
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env             # then open .env and add your GOOGLE_API_KEY
streamlit run streamlit_app.py
```

Open http://localhost:8501, upload a PDF in the sidebar, click **Process files**, and ask a question. The first run downloads the embedding and reranker models, so it takes a few minutes. The Streamlit app starts the FastAPI backend by itself.

To run the API on its own: `uvicorn app.main:app --reload`, then open http://localhost:8000/docs.

On a low-memory machine, use the smaller reranker by setting the environment variable `RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2` before starting.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | required | Gemini API key |
| `MODEL_NAME` | `gemini-3.5-flash-lite` | Gemini model used for answers |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model |
| `CHROMA_DB_PATH` | `./chroma_db` | Where the vector store is saved |
| `DATA_DIRECTORY` | `./data/uploaded_pdfs` | Where uploaded PDFs are saved |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `200` | Chunking settings (characters) |
| `TOP_K` | `20` | Candidates fetched before reranking |
| `RERANK_TOP_K` | `5` | Chunks kept after reranking |
| `RERANKER_MODEL` | `BAAI/bge-reranker-base` | Reranker model. Set it as a real environment variable (it is not read from `.env`). |

## API

| Method | Endpoint | Description |
|---|---|---|
| POST | `/upload/` | Upload a PDF (multipart form, field `file`) |
| POST | `/chat/` | Ask a question |
| GET | `/history/{session_id}` | Get the conversation for a session |
| DELETE | `/history/{session_id}` | Clear a session's history |
| GET | `/health` | Health check |

**Example**

```bash
curl -X POST http://localhost:8000/chat/ \
  -H "Content-Type: application/json" \
  -d '{"question": "Which projects use PostgreSQL?", "session_id": "demo"}'
```

```json
{
  "answer": "The projects that use PostgreSQL are ... [1] ... [3]",
  "sources": [
    {"id": 1, "file": "resume.pdf", "page": 1},
    {"id": 3, "file": "resume.pdf", "page": 1}
  ],
  "standalone_question": "Which projects use PostgreSQL?",
  "session_id": "demo"
}
```

## Deployment

The live demo runs on **Streamlit Community Cloud** (free). Because that platform runs a single Streamlit app, `streamlit_app.py` starts the FastAPI backend in a background thread inside the same process.

To deploy your own copy: fork the repo, create an app on [share.streamlit.io](https://share.streamlit.io) with `streamlit_app.py` as the main file and Python 3.11, and add these secrets:

```toml
GOOGLE_API_KEY = "your_key_here"
MODEL_NAME = "gemini-3.5-flash-lite"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
```

## Design decisions

- **Hybrid plus reranking:** dense search finds paraphrases, BM25 finds exact terms, and the reranker sorts the merged candidates. The benchmark shows where each helps.
- **Reciprocal Rank Fusion:** merges rankings without having to compare scores from different systems.
- **Page-level metadata:** every chunk keeps its file name and page number, so every answer can point to its source.
- **Refusal over guessing:** the prompt tells the model to answer only from the context, and "not found" answers return no sources.
- **Replace on re-upload:** uploading the same file again deletes its old chunks first.
- **One process for hosting:** the UI starts the API itself, so the whole app fits on free single-app hosting.

## Limitations

- No OCR: scanned PDFs without a text layer are rejected.
- Chat history is kept in memory, and uploaded data is not persistent on the free demo host (it resets on restart).
- Single user: no login or per-document permissions.
- The demo uses a free Gemini quota, so heavy use can make answers fail.
- Tables are extracted as plain text, so numeric tables may lose structure.
- The evaluation measures retrieval only, on a small LLM-generated question set.

## Future improvements

- Answer-level evaluation (faithfulness and correctness)
- Persistent storage and a hosted vector database
- OCR for scanned PDFs
- Streaming answers and per-user sessions with login
- Docker setup


## Author

**Pravin Chavan**
[LinkedIn](https://www.linkedin.com/in/iampravinchavan) · [GitHub](https://github.com/cpravin2110) · [Portfolio](https://cpravin2110.github.io/PravinPortfolio)
