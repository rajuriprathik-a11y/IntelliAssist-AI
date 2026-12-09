# IntelliAssist AI — Smart Document AI Assistant

IntelliAssist AI is an end-to-end **Retrieval-Augmented Generation (RAG)** document assistant built with **Python**, **Streamlit**, **modular LangChain packages**, **Hugging Face Sentence Transformers (`all-MiniLM-L6-v2`)**, **FAISS**, and **Google Gemini**.

Users can upload **PDF**, **TXT**, and **DOCX** files, run local semantic search, ask context-aware questions with verified source citations, generate document summaries, inspect query sentiment and intent, and monitor live workspace analytics.

---

## Key Features

1. **Multi-Format Document Upload (`PDF`, `TXT`, `DOCX`):**
   - Page-by-page PDF extraction (`PyMuPDF`), heading/table-aware DOCX extraction (`python-docx`), and multi-encoding TXT decoding (`UTF-8-SIG`, `UTF-8`, `CP1252`, `Latin-1`).
   - Validation for unsupported extensions, empty files, oversized files (25 MB limit), binary TXT payloads, corrupt files, password-protected PDFs, and scanned/zero-text PDFs.
   - SHA-256 duplicate detection and per-document deletion.
2. **Semantic Search:**
   - Local 384-dimensional CPU embeddings via `sentence-transformers/all-MiniLM-L6-v2` and `FAISS` cosine similarity scoring.
   - Configurable `Top-K`, minimum similarity threshold, and document filter—works locally with no API key required.
3. **Grounded RAG Chatbot (`Google Gemini` — `gemini-3.5-flash`):**
   - Retrieves relevant chunks from FAISS, condenses follow-up questions with recent conversation history, and enforces strict document-only grounding.
   - Explicitly isolates uploaded text inside `<document_sources>` as untrusted reference content.
   - Returns clear fallbacks when no documents are indexed or retrieval falls below the similarity threshold.
4. **Validated Source Citations:**
   - Parses inline `[Source N]` markers and maps them strictly to the corresponding retrieved chunk (`filename`, `Page` or `Section`, relevance score, `chunk_id`, and excerpt).
   - Rejects out-of-range citation IDs and never displays uncited passages as cited.
5. **Document Summarisation:**
   - Summarises either a single selected document or all uploaded documents in **Executive Summary**, **Key Points**, or **Detailed Summary** format.
   - Automatically splits long documents into bounded batches and combines intermediate summaries via Map-Reduce synthesis.
6. **Sentiment & Intent Analysis:**
   - Independently classifies user query **Sentiment** (`Positive`, `Neutral`, `Negative`, `Urgent`) and **Intent** (`Question`, `Summarisation`, `Comparison`, `Clarification`, `Out-of-Scope`) with short explanations and deterministic rule-based fallback.
7. **Conversation History & Insights Dashboard:**
   - Session-scoped multi-turn chat history with a **Clear Chat** control.
   - Live **Insights** tab showing uploaded documents, indexed chunks, conversation counts, document table, and sentiment/intent distribution charts.

---

## System Architecture

![System Architecture](assets/architecture_diagram.png)

![RAG Workflow](assets/workflow_diagram.png)

### Project Structure

```text
IntelliAssist-AI/
├── app.py                     # Four-tab Streamlit web interface
├── requirements.txt           # Pinned Python dependencies
├── .env.example               # Environment variable template (no real keys)
├── .gitignore                 # Excludes .env, secrets.toml, .venv, caches
├── .streamlit/config.toml     # Streamlit server & upload configuration
├── src/
│   ├── config.py              # Settings and secure secret/env resolution
│   ├── schemas.py             # Pydantic data models
│   ├── ingestion.py           # PDF/TXT/DOCX extraction, cleaning, chunking
│   ├── vector_store.py        # all-MiniLM-L6-v2 embeddings + FAISS index
│   ├── llm_client.py          # Google Gemini client + normalized error handling
│   ├── rag.py                 # Grounded RAG orchestration + citation validation
│   ├── summarizer.py          # Single-pass & chunked Map-Reduce summarisation
│   └── analysis.py            # Sentiment & intent parsing + rule-based fallback
├── tests/                     # Automated unit, mocked-LLM, and Streamlit AppTest suite
├── assets/                    # Architecture and workflow diagrams
├── reports/                   # Final project report & evaluation report PDFs
└── presentation/              # Slide deck (PPTX) and demo script
```

---

## Installation & Setup

1. **Clone the repository and create a virtual environment:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Configure your Google Gemini API key:**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set your key:

   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```

   Alternatively, configure `.streamlit/secrets.toml` for local secret management or paste a session-only key into the masked sidebar field at runtime.

---

## Streamlit Community Cloud Deployment

1. Push the project repository to GitHub with `app.py`, `requirements.txt`, `.streamlit/config.toml`, and `src/` intact (verify `.env` and `.streamlit/secrets.toml` are excluded by `.gitignore`).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and choose **New app** (`Create app`).
3. Select the `IntelliAssist-AI` repository, branch `main`, and main file path `app.py`.
4. Under **Advanced settings → Secrets**, add your Gemini configuration in TOML format:

   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key_here"
   GEMINI_MODEL_NAME = "gemini-3.5-flash-lite"
   ```

5. Click **Deploy**. On initial launch, Streamlit Cloud installs packages from `requirements.txt` and caches the local `sentence-transformers/all-MiniLM-L6-v2` embedding model.

---

## Usage Guide

Launch the Streamlit web application:

```bash
.venv/bin/streamlit run app.py
```

1. **Upload Documents:** Use the **Document Workspace** sidebar to upload `.pdf`, `.txt`, or `.docx` files and click **Process Uploaded Files**.
2. **Semantic Search:** Open the **Semantic Search** tab to retrieve ranked passages with similarity scores and source metadata (works offline without an API key).
3. **Chat & Citations:** Open the **Chat** tab to ask questions, inspect expandable **Source Citations**, view **Sentiment & Intent** badges, or click **Clear Chat**.
4. **Summarise:** Open the **Summarise** tab to generate an **Executive Summary**, **Key Points**, or **Detailed Summary** for one or all documents.
5. **Insights:** Open the **Insights** tab to inspect live document, chunk, conversation, sentiment, and intent analytics.

---

## Testing

Run the full automated test suite:

```bash
.venv/bin/pytest -v
```

Latest verified suite status (with `GEMINI_API_KEY` configured in `.env`):
- **28 passed, 0 failed, 0 skipped** (`85.19s`)
- Includes **26 offline / embedding / mocked-LLM tests** (`ingestion`, `vector_store`, `rag`, `summarizer`, `analysis`, `AppTest` UI) plus **2 live Gemini (`gemini-3.5-flash`) integration tests** (`tests/test_rag.py::test_live_gemini_rag_integration` and `tests/test_summarizer.py::test_live_gemini_summarisation`).
- When `GEMINI_API_KEY` is absent, the 2 live tests are skipped cleanly (`26 passed, 2 skipped`).

---

## Application Verification Notes

- Live end-to-end UI verification at `http://127.0.0.1:8501` confirmed multi-file upload (`PDF`, `DOCX`, `TXT`), FAISS Semantic Search, live `gemini-3.5-flash` RAG Chat with validated `[Source N]` citations, insufficient-evidence refusal, multi-document **Executive Summary** / **Key Points** / **Detailed Summary**, independent **Sentiment & Intent** display, and live **Insights** charts with zero exceptions.
- You can optionally capture updated screenshots for your own portfolio showcase from a live session.

---

## Known Limitations

- **No OCR for Scanned PDFs:** Image-only PDFs return an explicit error rather than performing OCR.
- **Session-Scoped Storage:** Indexed FAISS vectors and conversation history reside in `st.session_state` and reset on session reload or server restart.
- **Transient Gemini API Latency & Retries:** Live `gemini-3.5-flash` calls can occasionally experience transient load spikes (`~15–40s` on multi-document synthesis or temporary `503`/`504` responses), mitigated by `max_retries=3` and `timeout=60.0`.
- **Non-Blocking Warning:** `langchain_community.vectorstores.FAISS` emits one deprecation warning during `pytest` runs.

---

## Security Notes

- **Never commit `.env` or `.streamlit/secrets.toml`**. Both files, along with `.venv/`, `__pycache__/`, and `.pytest_cache/`, are excluded by `.gitignore`.
- Uploaded document contents are wrapped in `<document_sources>` / `<document_content>` delimiters and explicitly treated as untrusted reference text rather than system instructions.
- Session-entered API keys remain strictly in `st.session_state` memory and are never written to disk.
