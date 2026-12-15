# 📄 Document Q&A — RAG System

Ask natural-language questions about your PDFs and get grounded, cited answers — built with a full Retrieval-Augmented Generation pipeline from scratch (no black-box framework hiding the steps).

## Why I built this

I wanted to actually understand every stage of a RAG pipeline — extraction, chunking, embeddings, vector search, prompt construction, and guardrails against hallucination — rather than just calling a `VectorstoreIndexCreator()` one-liner. Every module here is small enough to read end to end.

## Architecture

```
PDF → Text Extraction → Chunking → Embeddings → Vector DB (FAISS)
    → Semantic Retrieval → Context + Question → LLM → Grounded Answer + Sources
```

## Tech stack

Python · FastAPI · Streamlit · PyMuPDF · LangChain (text splitting) · sentence-transformers / OpenAI embeddings · FAISS · OpenAI GPT

## Features

- Extracts and cleans text from PDFs, page by page
- Overlapping chunking so answers don't get cut off at chunk boundaries
- Local (free) or OpenAI embeddings — configurable via `.env`
- FAISS vector search with persisted metadata (source file + page number)
- Guardrails: the model is instructed to say "I couldn't find that in the document" instead of hallucinating
- Source citations returned with every answer
- FastAPI backend + optional Streamlit chat UI

## Project structure

```
app/
├── extract.py       # PDF -> text
├── chunker.py        # text -> overlapping chunks
├── embeddings.py      # chunks -> vectors (local or OpenAI)
├── vectorstore.py     # FAISS index + metadata persistence
├── rag_chain.py        # retrieval + prompt + LLM call
└── main.py               # FastAPI routes
streamlit_app.py           # optional UI
tests/                      # pytest unit tests
```

## Setup

```bash
git clone https://github.com/<your-username>/doc-qa-rag.git
cd doc-qa-rag
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your OPENAI_API_KEY
```

## Run the API

```bash
uvicorn app.main:app --reload
```

Then:

```bash
curl -X POST "http://localhost:8000/documents/upload" -F "file=@sample.pdf"
curl -X POST "http://localhost:8000/documents/process?filename=sample.pdf"
curl -X POST "http://localhost:8000/ask" -H "Content-Type: application/json" \
  -d '{"question": "What is the work-from-home policy?"}'
```

## Run the Streamlit demo

```bash
streamlit run streamlit_app.py
```

## Example response

```json
{
  "answer": "Employees can work remotely up to 3 days per week, subject to manager approval.",
  "sources": ["Employee_Policy.pdf - Page 12"]
}
```

## Tests

```bash
pytest tests/
```

## What I'd add next

- [ ] Conversation memory (multi-turn follow-up questions)
- [ ] Reranking retrieved chunks before generation
- [ ] RAG evaluation with RAGAS
- [ ] Docker Compose deployment

## License

MIT
