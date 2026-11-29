# Biomedical Equipment AI Assistant

A Streamlit app for searching biomedical equipment manuals. Upload a searchable PDF, select the manual, ask a question, and inspect the retrieved text. The FastAPI backend handles ingestion, hybrid retrieval, and conversational context.

## Demo

![Animated walkthrough showing a PDF upload, a follow-up question, and a citation to page M-10.](assets/images/biomedical-assistant-demo.gif)

In this 20-second demo, the assistant indexes a synthetic equipment manual, answers how often to inspect the inlet filter, then handles the follow-up “Where should I record it?” The source panel shows the supporting excerpt on **M-10 (PDF page 1)**.

## Run locally

You need Python 3.12, [uv](https://docs.astral.sh/uv/), and a Gemini API key. Run the commands from `biomedical-equipment-ai-assistant`.

1. Create a `.env` file in this folder.

   ```dotenv
   GOOGLE_API_KEY=your_key_here
   ```

2. Start the API.

   ```bash
   uv sync --locked
   uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

3. Start Streamlit in a second terminal.

   ```bash
   uv run streamlit run frontend/ui.py --server.address=127.0.0.1
   ```

Open [Streamlit](http://localhost:8501) or [the API docs](http://localhost:8000/docs). Use `API_URL` in the Streamlit process environment to connect to a different API address.

Alternatively, start both services with `docker compose up --build` from the same folder. Chroma data is persisted in `chroma_db/`. Use distinct filenames for different manuals. If an older index was created with different embeddings or page metadata, use a fresh `CHROMA_DB_DIR` and re-upload the manuals.

## Try the merged workflow

1. Upload two PDFs containing searchable text. Select one in **Search manual**.
2. Ask a question whose answer appears in the selected manual. The draft appears as it is generated. When the response finishes, expand **Retrieved manual passages** and compare the numbered references with the excerpt, printed page label, and PDF page number.
3. Ask a follow-up in the same chat, then ask about a detail absent from the manual.

The API applies the manual filter to keyword and vector search. It uses prior questions in the same chat and manual scope to resolve a follow-up before retrieval. The source panel is built from retrieved PDF metadata. Gemini receives the text needed for embedding and answering. Use manuals you are authorized to share with the configured provider.

The app is designed for local use. Indexed manuals are shared by users of the same API instance, and conversation history is kept in memory for that API process.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Check whether the API process is responding. |
| `GET /manuals` | List indexed filenames. |
| `POST /upload-manuals` | Upload PDFs as multipart fields named `files`. |
| `POST /ask` | Submit `question`, `session_id`, and an optional `manual` filename. Read the answer and source excerpts in the JSON response. |
| `POST /ask-stream` | Use the same request fields and send `Accept: application/x-ndjson` for structured streaming. Clients that omit this header receive the original plain-text format. |

The structured stream sends one JSON object per line. A `delta` event contains draft `text`. A `final` event contains the authoritative `response` with the same fields as `/ask`, including the retrieved excerpts and page labels. A failed stream sends an `error` event with a `message`. Streamlit discards a failed draft and saves only completed answers to the chat.

## Verification

Run the UI-to-API integration test with `uv run python -m unittest discover -s tests -v`. It uses Streamlit's app testing API, a loopback FastAPI server, a temporary Chroma database, synthetic PDFs, and deterministic substitutes for Gemini. It checks that a text chunk reaches the client before generation finishes, plus manual selection, follow-up retrieval, page labels, abstention, and interrupted streams.

To evaluate with Gemini, upload manuals and prepare a JSON array of labeled questions. Omit `manual` to search all manuals. Reuse a `session_id` for turns belonging to the same conversation.

```json
[
  {
    "question": "How often is the air filter inspected?",
    "manual": "demo.pdf",
    "expected_page": "M-10",
    "session_id": "demo-1"
  },
  {
    "question": "What is its warranty period?",
    "manual": "demo.pdf",
    "expect_abstention": true,
    "session_id": "demo-1"
  }
]
```

Run `uv run python -m eval.evaluate_rag path/to/cases.json`. The report contains each result, response time, and the passages used to generate the answer. The existing Ragas CSV and screenshots are historical results from the earlier API version.
