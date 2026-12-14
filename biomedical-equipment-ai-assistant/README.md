# Biomedical Equipment AI Assistant

A Streamlit app for asking questions about biomedical equipment manuals and checking the cited pages. The FastAPI backend handles ingestion, hybrid retrieval, and conversational context.

## V1.0 scope and architecture

This portfolio demo uses fictional manuals. Always inspect the underlying passages. The demo has no validation for real equipment servicing or clinical use.

1. Streamlit sends questions and the selected manual to FastAPI. PDF ingestion preserves the filename, printed page label and PDF page number.
2. For follow-ups, Gemini rewrites the question using earlier questions in the session. The retriever combines BM25 keyword matches with Chroma vector search and supplies up to six passages.
3. Gemini drafts a cited answer. The engine checks citation syntax and passage IDs before storing the final response. When retrieval spans multiple manuals, the engine buffers the draft so rejected comparisons never reach the screen.
4. For comparisons such as “Atlas every 30 days and Orion every 90 days [1, 2]”, the engine matches distinct leading names shared by filenames and passage headings. It compares numeric intervals following each name or preceding “for [name]” with the cited text. A conflicting value or unit for a single known interval triggers abstention. Ambiguous names, multiple schedules, implicit references and equivalent unit conversions can lead to missed conflicts or unnecessary abstentions. Other factual claims still require human review.

## Demo

**Start with a preloaded manual.** The Atlas and Orion samples are ready to search as soon as the app opens. [Open the live demo](https://biomedical-equipment-ai-assistant.streamlit.app/)

1. Under **Search manual**, use the preselected **Atlas Training Unit** or switch to **Orion Training Console**.
2. Ask “How often should I inspect the inlet filter?” Then ask “Where should I record it?” in the same chat.
3. Open **Retrieved manual passages** to check the supporting text. Atlas cites page **M-10** and Orion cites page **C-4**.
4. Select **All manuals** and ask “Compare the inlet filter inspection intervals for Atlas Training Unit and Orion Training Console. Give each interval once, then group both citations in one bracket.” Verify 30 days for Atlas and 90 days for Orion.

[See the live benchmark results](#live-demo-benchmark) for citation accuracy and time to first text, including follow-up questions.

[See the latest live retest](#latest-live-retest) for the example follow-ups and questions the manuals could not answer.

### Optional: try your own PDF

In the sidebar, open **Try your own PDF (optional)**, choose a shareable PDF with searchable text (up to 2 MB and 10 pages), and click **Index for this session**. You can ask questions about it under **Your PDF**. The upload is available only in your session for up to 30 minutes. Use **Remove my PDF** to remove it sooner. No admin token is needed. Gemini receives relevant excerpts when answering questions.

### Recorded walkthrough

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

## Hosted demo mode

The demo starts with the fictional [Atlas Training Unit](sample_manuals/atlas-training-manual.pdf) and [Orion Training Console](sample_manuals/orion-training-manual.pdf) manuals. Visitors can ask questions and inspect citations in separate Streamlit sessions. The public server exposes Streamlit, and FastAPI listens on the container's loopback interface. The API applies per-session and instance-wide chat limits.

To preview the hosted configuration locally, set `GOOGLE_API_KEY` in the process environment and run `uv run python -m app.serve_demo`. Open [the demo](http://localhost:8080). Set a strong `DEMO_ADMIN_TOKEN` in the server environment to enable uploads to the shared library. Open **Administrator access** in the sidebar and enter the token to unlock the shared upload form.

Use synthetic or shareable PDFs for demo uploads. Admin uploads and chat history are stored on the current instance. When it restarts, the two bundled manuals are indexed again.

Visitors can index one PDF in their own session without an admin token. Searchable text and chat history are indexed in memory and available to that session for up to 30 minutes. The demo excludes the PDF from the shared library and **All manuals** search. **Remove my PDF** or **Clear chat** removes it from the active session, and a new upload replaces the old one. Gemini receives the selected excerpts needed to answer a question. The demo also limits upload frequency and the number of active sample PDFs.

### Deploy on Streamlit Community Cloud

Community Cloud provides free hosting for a public recruiter demo. Connect GitHub, choose `main` in `balakrishna-arigala26/ai-engineer-portfolio`, and set the entrypoint to `biomedical-equipment-ai-assistant/community_demo.py`. Select Python 3.12. The entrypoint starts the same loopback FastAPI service, using the dependency lockfile beside it.

In the app's **Secrets** settings, add a Gemini key from a Free Tier project with billing disabled and a separate administrator token.

```toml
GOOGLE_API_KEY = "replace-with-your-free-tier-key"
DEMO_ADMIN_TOKEN = "replace-with-a-long-random-token"
```

The app uses Gemini 3.5 Flash-Lite and Gemini Embedding 2 by default. Free-tier quota still applies. Community Cloud may put an idle app to sleep, and a visitor can wake it from the app page. [Streamlit deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing)

### Deploy to Cloud Run

Use a billing-enabled Google Cloud project with Cloud Run source deployment access. Provision separate Secret Manager secrets for the Gemini key and admin token, and grant the demo's runtime service account access to those two secrets. Run the following command from this project folder with the appropriate project, region, service account, and secret versions.

```bash
gcloud run deploy biomedical-assistant-demo --source . \
  --project="$DEMO_PROJECT_ID" --region="$DEMO_REGION" \
  --service-account="$DEMO_SERVICE_ACCOUNT" \
  --allow-unauthenticated --port=8080 --command=python --args=-m,app.serve_demo \
  --memory=1Gi --cpu=1 --min-instances=0 --max-instances=1 --concurrency=12 \
  --set-secrets=GOOGLE_API_KEY=biomedical-gemini-key:1,DEMO_ADMIN_TOKEN=biomedical-admin-token:1
```

The source upload list is limited to code, dependency files, and the two sample manuals. Review it with `gcloud meta list-files-for-upload` before publishing.

## Try the merged workflow

1. Upload two PDFs containing searchable text. Select one in **Search manual**.
2. Ask a question whose answer appears in the selected manual. The draft appears as it is generated. When the response finishes, expand **Retrieved manual passages** and compare the numbered references with the excerpt, printed page label, and PDF page number.
3. Ask a follow-up in the same chat, then ask about a detail absent from the manual.

The API applies the manual filter to keyword and vector search. It uses prior questions in the same chat and manual scope to resolve a follow-up before retrieval. The source panel is built from retrieved PDF metadata. Gemini receives the text needed for embedding and answering. Use manuals you are authorized to share with the configured provider.

Indexed manuals are shared by users of the same API instance. Conversation history is scoped to the session and selected manual and is kept in memory for that API process.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Check whether the API process is responding. |
| `GET /manuals` | List indexed filenames. |
| `POST /upload-manuals` | Add PDFs to the shared library as multipart fields named `files`. Hosted demo mode requires the admin bearer token. |
| `GET / POST / DELETE /session-manual` | Read, index, or remove the hosted visitor session’s sample PDF. Streamlit passes the current session ID in the `X-Demo-Session` header. |
| `POST /ask` | Submit `question`, `session_id`, and an optional `manual` filename. Read the answer and source excerpts in the JSON response. |
| `POST /ask-stream` | Use the same request fields and send `Accept: application/x-ndjson` for structured streaming. Clients that omit this header receive the original plain-text format. |

The structured stream sends one JSON object per line. A `delta` event contains draft `text`. A `final` event contains the authoritative `response` with the same fields as `/ask`, including the retrieved excerpts and page labels. A failed stream sends an `error` event with a `message`. Streamlit discards a failed draft and saves only completed answers to the chat.

## Live demo benchmark

On **30 November 2026**, I tested 10 turns across four browser chat sessions on the public Streamlit demo. Each session selected one of the two bundled one-page fictional manuals. Follow-ups used the same chat as the preceding question.

| Question type | Result | Median time to first text | Observed range |
| --- | --- | ---: | ---: |
| Initial | 4/4 correct answers with the correct page citation | 1.38 s | 1.27–1.75 s |
| Follow-up | 4/4 correct answers with the correct page citation | 2.07 s | 1.67–2.26 s |
| All answerable questions | 8/8 correct answers with the correct page citation | 1.71 s | 1.27–2.26 s |
| Questions without evidence | 2/2 correctly said the answer was unavailable | 1.81 s | 1.70–1.92 s |

**Method.** I timed from just before submitting each question to the browser automation first detecting rendered assistant answer text. The measurements include browser and network overhead and cover a warm app instance. A citation passed when the answer gave the expected fact, its numbered reference resolved to the selected manual and expected page, and the excerpt supported that fact. Both cited pages are PDF page 1.

| Session | Turn | Question | Verified answer and source | First text |
| --- | --- | --- | --- | ---: |
| Atlas 1 | Initial | How often should I inspect the inlet filter? | Every 30 days · M-10 | 1,746 ms |
| Atlas 1 | Follow-up | Where should I record it? | Atlas Maintenance Log · M-10 | 2,100 ms |
| Atlas 1 | Unsupported | What is the warranty period for the Atlas Training Unit? | Correctly abstained | 1,699 ms |
| Orion 1 | Initial | How often should I inspect the inlet filter? | Every 90 days · C-4 | 1,265 ms |
| Orion 1 | Follow-up | Where should I record it? | Orion Service Checklist · C-4 | 2,256 ms |
| Orion 1 | Unsupported | Which replacement part number should I order for the inlet filter? | Correctly abstained | 1,919 ms |
| Atlas 2 | Initial | Which log is used for inlet filter inspections? | Atlas Maintenance Log · M-10 | 1,349 ms |
| Atlas 2 | Follow-up | How often should I do that? | Every 30 days · M-10 | 1,674 ms |
| Orion 2 | Initial | Where do I document an inlet filter inspection? | Orion Service Checklist · C-4 | 1,401 ms |
| Orion 2 | Follow-up | How often is it due? | Every 90 days · C-4 | 2,032 ms |

## Post-restart verification

During the live upload test, the app rejected an invalid admin token and kept the upload form locked. An authorized admin then indexed a synthetic Atlas test PDF, which was removed afterward. After restarting, I verified that **Search manual** listed only the two bundled sample manuals.

### Latest live retest

On **30 November 2026**, I retested the public app after deploying the follow-up fix. I selected each preloaded manual, asked “How often should I inspect the inlet filter?” and then asked “Where should I record it?” in the same chat. I checked the completed follow-up answer against its cited passage.

| Sample manual | Inspection interval | Follow-up answer | Verified follow-up citation |
| --- | --- | --- | --- |
| Atlas Training Unit | Every 30 days | Atlas Maintenance Log | M-10 (PDF page 1) |
| Orion Training Console | Every 90 days | Orion Service Checklist | C-4 (PDF page 1) |

I then asked a question the selected manual did not cover in each chat.

- **Atlas** — “What is the warranty period for the Atlas Training Unit?”
- **Orion** — “Which replacement part number should I order for the inlet filter?”

The app answered both with “I cannot find this in the uploaded manuals.”

## Verification

Run the UI-to-API integration test with `uv run python -m unittest discover -s tests -v`. It uses Streamlit's app testing API, a loopback FastAPI server, a temporary Chroma database, synthetic PDFs, and deterministic substitutes for Gemini. It checks that a text chunk reaches the client before generation finishes, plus manual selection, follow-up retrieval, page labels, abstention, and interrupted streams.

## Multi-page benchmark

The 14 December 2026 V1 candidate run with live Gemini scored 20/20 for answer correctness, 20/20 for citation support and 4/4 for abstention. Results apply to these fictional fixtures only. A separate integration test exercises the Atlas and Orion interval comparison in both word orders.

The [24 labeled questions](eval/benchmark_cases.json) use three original, fictional four-page classroom-simulator manuals. These benchmark fixtures can be shared and contain no vendor documents or clinical instructions.

- [Atlas FT-200](eval/benchmark_manuals/atlas-ft200-simulator-manual.pdf)
- [Atlas FT-210](eval/benchmark_manuals/atlas-ft210-simulator-manual.pdf)
- [Orion QC-40](eval/benchmark_manuals/orion-qc40-simulator-manual.pdf)

The dataset includes 20 answerable questions and four deliberately unsupported questions. It tests manual scoping, similar Atlas model names, overlapping printed page labels and message codes, follow-ups in the same chat, all-manual search, and one answer that needs two cited pages.

From this project folder, run the suite with a configured Gemini key. This indexes the fixtures in a temporary database and sends their text and the benchmark questions to the configured Gemini models.

```bash
uv run --locked python -m eval.evaluate_rag eval/benchmark_cases.json \
  --manuals-dir eval/benchmark_manuals --output eval/results.json
```

The evaluator reports separate scores and stores the response, retrieved passages, and elapsed time for each turn.

| Metric | What passes |
| --- | --- |
| Answer correctness | The entire answer, after removing reference markers and normalizing formatting, matches the expected short answer or a labeled whole-answer expression. Review unmatched paraphrases in the report. |
| Citation support | The passages actually cited in the answer collectively contain every labeled evidence quote on the expected manual and page. Each cited reference must resolve to one of those quotes. |
| Abstention correctness | An unsupported question receives the standard abstention response. These cases have their own denominator. |

The citation score measures coverage of the labeled evidence. A wrong answer can cite the right evidence and still fail the overall case. The scorer does not judge whether arbitrary additional claims follow from a passage.

To author new cases, use `expected_answer`, an optional `answer_pattern` string or list of regular expressions for normalized answer variants, and `expected_evidence` entries with `manual`, `page`, and `quote`. Omit the top-level `manual` to search all indexed manuals. Reuse a `session_id` and the same manual scope on consecutive turns to test a follow-up. For an unsupported question, set `expect_abstention` to `true`.

You can omit `--manuals-dir` to use an existing index. Older datasets with `expected_page` and `expected_manual` (or `manual`) still run and report a legacy page match. The existing Ragas CSV and screenshots are historical results from an earlier API version.

### Answer scorer validation

The [development examples](eval/answer_scorer_validation.json) pair a valid answer with a plausible wrong answer for 12 existing benchmark questions. A [separate validation set](eval/answer_scorer_holdout.json) checks the revised patterns on fresh wording for existing questions. Wrong answers include model swaps, changed units, unsupported conditions, and contradictions within otherwise correct replies.

Run either audit from this project folder. The runner reports correct answers accepted, wrong answers rejected, and the case IDs for any errors. CI checks the expected decisions on the development examples and guards against false accepts on the separate validation set.

```bash
uv run --locked python -m eval.evaluate_answer_scorer
uv run --locked python -m eval.evaluate_answer_scorer --responses eval/answer_scorer_holdout.json
```
