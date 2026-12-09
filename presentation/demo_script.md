# IntelliAssist AI — 5–7 Minute Demonstration Video Script & Storyboard

**Target Duration:** ~6 minutes  
**Recording Format:** 1080p screen capture + clear English voiceover  
**Pre-Recording Checklist (Complete Before Recording):**
1. Ensure `.env` contains a valid `GEMINI_API_KEY` (verified suite passes with `28 passed, 0 failed, 0 skipped` using `gemini-3.5-flash`).
2. Prepare 2–3 clean sample files to upload live (for example, a multi-page PDF report, a DOCX technical guide, and a TXT release note).
3. Start the application locally: `.venv/bin/streamlit run app.py` and verify `http://localhost:8501` loads cleanly in the browser.

---

## Storyboard & Script

### 1. Introduction & Project Overview (`0:00 – 0:50`)
- **Visual:** Slide 1 (`Title`) and Slide 2 (`Problem Statement`) from `IntelliAssist_AI_Presentation.pptx` (or webcam + title slide).
- **Script:**
  > "Hello, I am **[Your Name]**, and today I am presenting **IntelliAssist AI** — a Smart Document AI Assistant built with Python, Streamlit, LangChain, Sentence Transformers, FAISS, and Google Gemini.  
  > Traditional keyword search struggles when your question uses different words than the document, while standard chatbots can hallucinate or fail to tell you where an answer came from. IntelliAssist AI solves this using Retrieval-Augmented Generation, giving users context-aware answers backed by verified page and section citations."

### 2. System Architecture & Technologies (`0:50 – 1:40`)
- **Visual:** Show `assets/architecture_diagram.png` and `assets/workflow_diagram.png` (Slides 6–7).
- **Script:**
  > "Here is the layered architecture of IntelliAssist AI. At the top is a four-tab Streamlit interface. Underneath, modular Python services handle document ingestion using PyMuPDF and python-docx, overlapping text chunking, local CPU embeddings using `all-MiniLM-L6-v2`, and vector storage in FAISS. When a user asks a question, FAISS retrieves the most relevant chunks above a configurable similarity threshold, wraps them as untrusted source blocks, and passes them to Google Gemini (`gemini-3.5-flash`) with strict grounding and citation rules."

### 3. Document Upload & Processing (`1:40 – 2:30`) — **[SCREEN RECORDING REQUIRED]**
- **Visual:** Switch to live Streamlit app (`http://localhost:8501`). Drag and drop a sample multi-page PDF and DOCX into the sidebar uploader and click **Process Uploaded Files**.
- **Action:** Point out the indexing confirmation message, document count, chunk count, and duplicate-detection safety.
- **Script:**
  > "Now let's see the live application. In the Document Workspace sidebar, I will upload a multi-page PDF and a DOCX file and click **Process Uploaded Files**. IntelliAssist validates the files, computes a SHA-256 hash to prevent duplicate indexing, extracts text page-by-page and section-by-section, and indexes the chunks in FAISS."

### 4. Semantic Search Demonstration (`2:30 – 3:15`) — **[SCREEN RECORDING REQUIRED]**
- **Visual:** Click the **Semantic Search** tab, enter a conceptual query (different wording from exact keywords in the PDF), and click **Search**.
- **Action:** Highlight the ranked passages, cosine similarity score, filename, and page/section label.
- **Script:**
  > "Before even calling the language model, the **Semantic Search** tab lets us query documents by meaning. Notice how each returned passage displays its similarity score, original filename, page number or section, and chunk ID."

### 5. RAG Chatbot, Source Citations & Guardrails (`3:15 – 4:35`) — **[SCREEN RECORDING REQUIRED — Live Gemini Key Needed]**
- **Visual:** Switch to the **Chat** tab.
  1. Ask a factual question answered in the uploaded PDF.
  2. Expand **Source Citations** beneath the response to show filename, page number, relevance score, and exact excerpt.
  3. Ask a follow-up question referencing the prior turn.
  4. Ask an out-of-domain question not covered in the uploaded files to demonstrate the insufficient-evidence guardrail.
- **Script:**
  > "Next, in the **Chat** tab, I'll ask a question whose answer is inside our PDF. Gemini generates a grounded answer with inline numbered references like `[Source 1]`. Expanding **Source Citations** reveals the exact source document, page number, relevance score, and quoted excerpt.  
  > Let's ask a follow-up question — IntelliAssist condenses the conversation context before querying FAISS. And if I ask something completely unrelated to the uploaded files, the similarity guardrail and grounding prompt refuse to fabricate an answer."

### 6. Sentiment & Intent Analysis (`4:35 – 5:05`) — **[SCREEN RECORDING REQUIRED]**
- **Visual:** Zoom briefly on the **Sentiment** and **Intent** line rendered directly beneath the assistant response (e.g., an urgent or comparison query).
- **Script:**
  > "Alongside every response, IntelliAssist displays independent **Sentiment** and **Intent** classifications — separating the user's tone, such as Neutral or Urgent, from their goal, such as Question, Comparison, or Summarisation — with a short explanation."

### 7. Document Summarisation (`5:05 – 5:45`) — **[SCREEN RECORDING REQUIRED — Live Gemini Key Needed]**
- **Visual:** Switch to the **Summarise** tab. Select either an individual document or **All Uploaded Documents**, choose **Key Points** or **Executive Summary**, and click **Generate Summary**.
- **Script:**
  > "In the **Summarise** tab, users can summarise either a single document or all uploaded documents in Executive Summary, Key Points, or Detailed Summary format. Long documents are automatically split into bounded batches and synthesised into a unified summary listing every included file."

### 8. Insights Dashboard & Conclusion (`5:45 – 6:30`) — **[SCREEN RECORDING REQUIRED]**
- **Visual:** Switch to the **Insights** tab showing live document counts, chunk metrics, document table, and sentiment/intent distribution charts; finish on Slide 12 (`Conclusion`).
- **Script:**
  > "Finally, the **Insights** tab computes live metrics directly from session state: uploaded documents, indexed chunks, conversation turns, and sentiment and intent distributions.  
  > Key engineering challenges included ensuring citation accuracy, avoiding hallucinations on low-relevance queries, and handling transient API latency with retries (`max_retries=3`, `timeout=60s`); we also keep document and chat state session-scoped without OCR for scanned PDFs, and verified all 28 automated tests pass cleanly. Thank you for watching!"
