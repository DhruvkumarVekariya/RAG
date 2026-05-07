# PDF-based RAG Assistant

This sample project builds a PDF-based Retrieval-Augmented Generation assistant using:
- Python
- LangChain
- ChromaDB
- HuggingFace embeddings
- HuggingFaceHub or OpenAI as the LLM backend

## Setup

1. Create a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Copy `.env.example` to `.env` and configure:

```bash
copy .env.example .env
```

4. Set `HUGGINGFACEHUB_API_TOKEN` and optionally `HUGGINGFACEHUB_MODEL`.

## Usage

Build the vector store and ask questions from a PDF:

```bash
python app.py --pdf path\to\your\document.pdf --query "What is the main topic of this document?"
```

If you want to rebuild the index after uploading a new PDF:

```bash
python app.py --pdf path\to\your\document.pdf --query "What does it say about ..." --rebuild
```

### Web UI

Start the Gradio app:

```bash
python web_app.py
```

Then upload a PDF, build the index, and ask questions from the browser.

### Code structure

- `app.py` — CLI entrypoint for building/loading the index and querying the model.
- `rag_assistant.py` — reusable helper functions for PDF extraction, chunking, embeddings, and retrieval.
- `web_app.py` — browser-based interface using Gradio.

## Notes

- This assistant extracts text from the PDF, chunks it, stores embeddings in ChromaDB, and answers queries via retrieval.
- You can use either `HuggingFaceHub` (recommended) or `OpenAI` by setting the proper environment variables.
- The store persists to `./chroma_db` by default.

## ChromaDB Persistence

The vector embeddings are persisted to disk in the `persist_directory` (default: `./chroma_db`). This means:

- First run with a PDF builds and saves the index to disk
- Subsequent runs load the cached index from disk (faster, no re-indexing needed)
- Use `--rebuild` flag to force re-indexing

### Verifying Persistence

To verify persistence is working:

```bash
python app.py --pdf path\to\your\document.pdf --query "What is this document about?"
```

Check that `./chroma_db` directory contains:
- `chroma.db` — the vector database file
- `data/` folder — metadata and auxiliary files

To test persistence independently:

```bash
python test_persistence.py
```

Note: You'll need a `test_sample.pdf` in the project root for the test.
