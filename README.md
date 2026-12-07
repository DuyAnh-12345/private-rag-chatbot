# Private RAG Chatbot

A single-user, local chatbot that answers questions about your documents. It extracts text, splits it into chunks, embeds those chunks with Ollama, and stores them in Chroma. At question time, it retrieves relevant chunks and asks a local Ollama chat model to answer from them.

## Features

- Upload and index PDF, TXT, Markdown, CSV, DOCX, and HTML files.
- Ask questions with either similarity search or maximum marginal relevance (MMR).
- View the retrieved filename, PDF page, and text excerpt by expanding **Retrieved excerpts** below an answer.
- Ask follow-up questions: the app rewrites them using recent chat history before searching.
- Summarize one indexed document, including longer documents that need several summarization passes.
- List, replace, and delete individual indexed files. Re-uploading a file with the same name replaces its indexed chunks.
- Run locally with Streamlit, Ollama, and a persistent Chroma database.

## Requirements

- Python 3.9 or newer
- [Ollama](https://ollama.com/) running on your computer
- Enough disk space for `llama3.2` and `nomic-embed-text`

## Quick start

Start the Ollama app first, or run `ollama serve` in a separate terminal. Then, from the project directory, run:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

On Windows Command Prompt, activate the virtual environment with `.venv\Scripts\activate.bat` instead of `source .venv/bin/activate`.

## Use the app

1. Select one or more files in the sidebar and click **Index files**. Selecting a file alone does not index it.
2. Ask a specific question about the indexed content. For example, `When does the Atlas team meet?`
3. Expand **Retrieved excerpts** beneath an answer to inspect the text used for retrieval.
4. Switch **Search strategy** between `similarity` and `mmr` to compare results. MMR favors a more diverse set of chunks.
5. Click **Summarize** beside a file to summarize that whole document. Large files can take longer because the model summarizes several sections before combining them.
6. Use **Delete** beside a file to remove its indexed chunks. **Clear conversation** removes the visible chat history but keeps indexed files.

PDF page numbers are preserved when text can be extracted. CSV rows retain their column names; DOCX paragraphs and tables and visible HTML text are extracted. Scanned PDFs without a text layer are not OCR-processed.

## Configuration and local data

The defaults use `llama3.2` for answers, `nomic-embed-text` for embeddings, and Ollama at `http://localhost:11434`. To change them, set the environment variables listed in `.env.example` before starting Streamlit. For example:

```bash
export OLLAMA_CHAT_MODEL=llama3.2
export OLLAMA_EMBED_MODEL=nomic-embed-text
export OLLAMA_HOST=http://localhost:11434
```

The app reads environment variables directly; it does not automatically load `.env.example`. Keep the same embedding model for indexing and querying an existing collection. If you change embedding models, rebuild the local index.

Chroma stores indexed chunks in `data/chroma/`. The `data/` directory, `.venv/`, and `.env` are ignored by Git. With the default Ollama host, document processing and model calls remain on your computer. Configure a remote Ollama host only if you intend to send document text there.

## Tests

Run the suite from the project directory with the virtual environment active:

```bash
python -m pytest -q
```

Tests use fake model and store objects for the application pipeline and cover document extraction, replacement and deletion, retrieval strategies, follow-up questions, and summarization. They do not measure answer quality from a real model; verify important questions and sources in the app as well.

## Current limits

This is a local, single-user application without authentication or a REST API. Retrieval uses a fixed distance cutoff of `0.85`, which has been tested on a small set of questions and may need calibration for other documents. The app does not yet support OCR, web ingestion, database ingestion, or cloud model providers.
