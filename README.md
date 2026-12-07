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

## Evaluate answer quality

`evaluate.py` runs annotated questions against the **currently indexed** documents using both similarity search and MMR. Start Ollama and index `evals/atlas.txt` through the app before trying the included example:

```bash
python evaluate.py --cases evals/example_cases.jsonl
```

The command prints a summary and writes a detailed CSV plus summary JSON to `data/evaluations/` (ignored by Git). Use `--strategy similarity` or `--strategy mmr` to test only one mode. Each JSONL line needs a unique `id`, `question`, and `should_refuse` boolean. For answerable questions, add `accepted_answers` (acceptable phrases, any one of which must appear in the response) and `expected_sources` (acceptable filenames, any one of which must be retrieved). Optional `history` contains prior `{ "role": "user" | "assistant", "content": "..." }` messages.

`answer_accuracy` counts correct answer phrases and correct refusals across all cases. `source_match_rate` checks retrieved filenames on answerable cases; it does **not** prove the cited text supports the answer. `refusal_accuracy` measures correctly refused unanswerable questions. `median_latency_seconds` excludes runs with errors; errors count as incorrect for accuracy. Inspect the CSV to see which questions fail.

The three included cases only demonstrate the tool. For CV claims, build a larger, independently annotated dataset with varied documents and unanswered questions, keep it separate from development examples, and report the dataset size, test conditions, and actual measured values. Avoid claiming time savings without a separate timed comparison against manual lookup.

For a larger practice run, index all four synthetic files in `evals/` (`orion_release.md`, `harbor_onboarding.txt`, `pine_support.csv`, and `cedar_policy.html`), then run `python evaluate.py --cases evals/evaluation_cases.jsonl`. This set contains 36 questions: 28 answerable and 8 unanswerable. These are fabricated examples, not real-world performance evidence. For a CV, evaluate separately on documents and questions that were not used to tune the app or construct these examples.

### Preliminary benchmark (7 December 2026)

A separate local benchmark used 30 questions (24 answerable, 6 requiring refusal) over three short, paraphrased fact sheets based on public [NASA](https://www.nasa.gov/international-space-station/space-station-facts-and-figures/), [National Park Service](https://www.nps.gov/yell/planyourvisit/parkfacts.htm), and [NOAA](https://www.noaa.gov/jetstream/tropical/tropical-cyclone-introduction/tropical-cyclone-classification) pages. The fact sheets and questions are in the Git-ignored `data/holdout/` directory. They were indexed into a separate, temporary Chroma collection, leaving the app's existing documents untouched. Both retrieval strategies were run three times against the same 30 questions using local Ollama.

| Strategy | Correct by run | Expected-answer phrase matches | Expected-filename matches | Correct refusals |
| --- | --- | --- | --- | --- |
| Similarity | 30/30, 29/30, 29/30 | 88/90 (97.8%) | 69/72 (95.8%) | 18/18 |
| MMR | 28/30, 27/30, 28/30 | 83/90 (92.2%) | 64/72 (88.9%) | 18/18 |

These are **automatic, small-sample benchmark results**, not human-verified answer accuracy or a claim about performance on arbitrary documents. `answer_accuracy` includes refusals, expected-answer matching is based on phrases, and expected-filename matching does not establish that the cited passage supports the answer. Different runs produced different results. No manual-lookup baseline has been timed, so **no time-saved percentage is available**. The three detailed CSV and JSON outputs are stored locally in `data/evaluations/holdout/` and are not committed to Git.

### Human-reviewed accuracy and time saved

The automatic score only checks whether an expected phrase appears and whether a filename matches. To measure defensible accuracy, first run `evaluate.py` on **new, independently annotated documents and questions**, then create a review sheet from the resulting CSV:

```bash
python benchmark.py prepare --results data/evaluations/YOUR-RUN-results.csv --strategy mmr
```

The command prints a new `*-mmr-review.csv` path. Open it in a spreadsheet editor and mark **every** `human_correct` cell `yes` or `no` after checking the answer against the document. For each answerable question, also mark `citation_supported` `yes` only if the retrieved excerpt actually supports the answer; otherwise mark `no`. For refusals, leave `citation_supported` blank. The review sheet includes excerpts for new evaluation runs; older CSVs may not have them, so inspect the app or source documents instead. Do not edit the original results CSV or commit review sheets containing private documents.

To measure time saved, use the same set of answerable lookup tasks for manual lookup and for the app. Include reading and verifying the source in **both** methods. You can type positive seconds into `manual_seconds` and `app_seconds`, or use the terminal timer for each method:

```bash
python benchmark.py time --review data/evaluations/YOUR-RUN-results-mmr-review.csv --case orion-version --method manual
python benchmark.py time --review data/evaluations/YOUR-RUN-results-mmr-review.csv --case orion-version --method app
```

Press Enter to start, find and verify the answer, then return to the terminal and press Enter to stop. Alternate which method goes first across tasks to reduce practice effects; ideally use independent people or matched questions. A case needs **both** times or neither. After reviewing every case, run:

```bash
python benchmark.py report --review data/evaluations/YOUR-RUN-results-mmr-review.csv
```

The report gives human-checked answer accuracy, grounded accuracy (correct answer plus supporting source), citation support, refusal accuracy, and paired-task time saved. Time saved uses total manual time versus total app time for the paired tasks. It reports the number of timed pairs; do not quote a percentage from only a few cherry-picked tasks. These measurements require human work and cannot be inferred from model latency alone.

## Current limits

This is a local, single-user application without authentication or a REST API. Retrieval uses a fixed distance cutoff of `0.85`, which has been tested on a small set of questions and may need calibration for other documents. The app does not yet support OCR, web ingestion, database ingestion, or cloud model providers.
