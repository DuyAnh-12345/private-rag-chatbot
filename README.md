# Private RAG Chatbot

A local, single-user chatbot for PDF, TXT, Markdown, CSV, DOCX, and HTML documents. Streamlit provides the interface, Ollama runs the chat and embedding models, and Chroma persists document chunks under `data/`.

## Setup

Use Python 3.9 or newer. Install Ollama and start it, then run:

```bash
ollama pull llama3.2
ollama pull nomic-embed-text
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Set environment variables from `.env.example` if you use another Ollama host or model.

Upload files in the sidebar, click **Index files**, and ask questions. Sources include filenames and PDF page numbers. Local data stays in `data/`, which Git ignores.

Choose **similarity** for the nearest chunks or **mmr** to favor diverse chunks from the search results. Both modes apply the same distance cutoff before generating an answer.

Use **Summarize** next to an indexed file to summarize that entire document. Longer files are summarized in groups before a final summary is generated.

Run tests with `pytest -q`.
