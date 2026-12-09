# IntelliAssist AI — Final Narrated Video Quality Report

## 1. Deliverables Summary

| Deliverable | Path | Size | Verified Format & Specs |
|---|---|---|---|
| Final Narrated Video | `presentation/IntelliAssist_AI_Final_Demo.mp4` | 17,666,326 bytes (~16.8 MiB) | MP4 (`isom`, `+faststart`), H.264 High (`1920x1080`, `30 fps`, `yuv420p`, `219 kb/s`), AAC LC (`44100 Hz`, mono, `152 kb/s`), duration `00:06:12.10` (`372.10s`) |
| Voice-over Track | `presentation/IntelliAssist_AI_Voiceover.mp3` | 8,932,039 bytes (~8.5 MiB) | MP3 generated via Microsoft Edge TTS (`en-IN-PrabhatNeural`), Indian English male narration, no background music, duration `372.10s` |
| Silent Screen Video | `presentation/IntelliAssist_AI_Demo_Silent.mp4` | 10,321,515 bytes (~9.8 MiB) | MP4 (`isom`, `+faststart`), H.264 High (`1920x1080`, `30 fps`, `yuv420p`), duration `372.18s` (silent master track) |
| Quality Audit Report | `presentation/final_video_quality_report.md` | — | This verification report |

---

## 2. Storyboard & Audio-Video Synchronization Verification

Every scene duration in `IntelliAssist_AI_Demo_Silent.mp4` was constructed directly from the Edge TTS segment timing manifest (`audio_manifest.json`) with cumulative alignment drift within `0.07s` over the full `372.10s` runtime:

| Scene | Visual Window (MP4) | Audio Window (MP3) | Visual Source | Verified Content |
|---|---|---|---|---|
| **Scene 1 — Introduction** | `0.00s – 65.40s` | `0.00s – 65.38s` | Title slide (`50.00s`) + live Streamlit home screen (`15.40s`) | All 7 mandatory details: Rajuri Prathik, IIT Gandhinagar, B.Tech, CSE, Second Year, LaunchED (AI & ML), exact mixed-experience statement, project title, clean app home screen (`gemini-3.5-flash-lite` configured), sidebar & 4 tabs |
| **Scene 2 — Problem Statement** | `65.40s – 98.13s` | `65.38s – 98.12s` | `slide_02_problem.png` (`32.73s`) | Lengthy PDFs/notes search challenge and project objective |
| **Scene 3 — Tools & Technologies** | `98.13s – 133.30s` | `98.12s – 133.28s` | `slide_03_tech.png` (`35.17s`) | Python, Streamlit, PyMuPDF, python-docx, LangChain, Sentence Transformers (`all-MiniLM-L6-v2`), FAISS, Google Gemini |
| **Scene 4 — Architecture & Workflow** | `133.30s – 179.27s` | `133.28s – 179.25s` | `slide_04a_arch.png` (`22.50s`) + `slide_04b_workflow.png` (`23.47s`) | `assets/architecture_diagram.png` and `assets/workflow_diagram.png` covering ingestion, embeddings, retrieval, grounded generation & citations |
| **Scene 5A — Document Upload** | `179.27s – 197.57s` | `179.25s – 197.53s` | Live Streamlit capture (`18.30s`) | Upload of `IntelliAssist_Technical_Spec.pdf` (`3 chunks`) and `Deployment_and_Operations_Guide.docx` (`3 chunks`), `Indexed Documents (2)`, `Total indexed chunks: 6` |
| **Scene 5B — Semantic Search** | `197.57s – 214.54s` | `197.53s – 214.49s` | Live Streamlit capture (`16.97s`) | Meaning-based query returning ranked passages across PDF pages and DOCX tables (`0.5496` top similarity) |
| **Scene 5C — RAG Chatbot & Citations** | `214.54s – 231.07s` | `214.49s – 231.02s` | Live Streamlit capture (`16.53s`) | Live `gemini-3.5-flash-lite` answer to `"What chunk size and overlap does IntelliAssist AI use?"` (`800` chars / `150` overlap `[Source 1]`) with expanded `[Source 1]` citation showing `IntelliAssist_Technical_Spec.pdf`, `Page 1`, relevance `0.6459`, chunk ID, and excerpt |
| **Scene 5D — Unsupported Questions** | `231.07s – 247.30s` | `231.02s – 247.28s` | Live Streamlit capture (`16.23s`) | Live query `"What is the CEO's annual salary?"` triggering evidence-based fallback (`minimum relevance threshold: 0.20`) without fabricated facts |
| **Scene 5E — Summarisation** | `247.30s – 264.10s` | `247.28s – 264.05s` | Live Streamlit capture (`16.80s`) | Dropdown showcasing all 3 formats (`Executive Summary`, `Key Points`, `Detailed Summary`) + live Gemini Executive Summary over `All Uploaded Documents (2)` with included document list (`Chunks processed: 6`) |
| **Scene 5F — Sentiment & Intent** | `264.10s – 278.87s` | `264.05s – 278.83s` | Live Streamlit capture (`14.77s`) | Live submission `"URGENT: Compare how PDF pages are extracted versus how DOCX sections are parsed!"` displaying separate `Sentiment: Urgent` and `Intent: Comparison` badges with explanations and grounded bulleted comparison |
| **Scene 5G — Insights Dashboard** | `278.87s – 291.84s` | `278.83s – 291.77s` | Live Streamlit capture (`12.97s`) | Real session metrics (`Uploaded Documents: 2`, `Indexed Chunks: 6`, `Conversation Messages: 6`, `Analyzed User Queries: 3`), document table, chunk charts, and Sentiment/Intent distribution charts (`Neutral: 2, Urgent: 1`, `Question: 2, Comparison: 1`) |
| **Scene 6 — Challenges & Solutions** | `291.84s – 329.61s` | `291.77s – 329.55s` | `slide_06_challenges.png` (`37.77s`) | Two separated panels covering Gemini model quota reliability and cross-document metadata/citation validation |
| **Scene 7 — Results & Conclusion** | `329.61s – 372.18s` | `329.55s – 372.11s` | Live Chat return (`16.00s`) + `slide_07_conclusion.png` (`26.57s`) | Summarizes implemented capabilities, verified `28 passed, 0 failed, 0 skipped` automated suite & live Gemini workflows, clean closing slide with project title |

---

## 3. Quality Checks Executed (Part 5 Checklist)

1. **Complete Narration Audio Audit (`read_file` on `IntelliAssist_AI_Voiceover.mp3`)**:
   - Verified natural Indian English male voice (`en-IN-PrabhatNeural`), conversational academic pacing, clear separation between scenes, zero background music, and verbatim inclusion of the mandatory LaunchED introduction, mixed-experience statement, all 7 walkthrough topics, Challenges & Solutions, and Final Results (`28 passed, 0 failed, 0 skipped`).
   - *Observed minor TTS phonetic limitation*: Edge TTS pronounces `PyMuPDF`, `python-docx`, `FAISS`, and `Gemini` with slight phonetic quirks; wording remains intelligible throughout and matches the approved script.
2. **Audio Signal Verification (`ffmpeg -af volumedetect` & `silencedetect`)**:
   - `mean_volume`: `-17.4 dB` (clean spoken loudness), `max_volume`: `-2.0 dB` (zero clipping).
   - No unintended dead-air gaps > `2.5s` inside the narration segments (the single `2.53s` quiet interval around `176.88s–179.41s` corresponds to the brief breath transition between Scene 4 diagrams and Scene 5 live application demo).
3. **Visual Frame Inspection Across Scenes (FFmpeg keyframe extraction + visual review)**:
   - Verified crisp `1920x1080` progressive H.264 rendering, clean typography and spacing on slide assets (`slide_01_title.png`, `slide_06_challenges.png`, `slide_07_conclusion.png`), and clean live UI renders (`f01_home.png`, `f05a_upload.png`, `f05b_search.png`, `f05c_rag.png`, `check_05d_245.png`, `f05e_sum.png`, `check_05f_276.png`, `f05g_insights.png`, `f07a_home.png`).
   - During mid-production inspection, Scene 5D and Scene 5F initially showed brief answer dwell times due to live LLM generation latency inside fixed audio windows; both clips were rebuilt from exact captured frames so the completed fallback answer (`minimum relevance threshold: 0.20`) and the separate `Sentiment: Urgent` / `Intent: Comparison` output remain clearly visible and readable for `>8s` each, verified afterward via `check_05d_245.png` and `check_05f_276.png`.
4. **Security & Workspace Hygiene**:
   - Zero terminal windows, desktop notifications, API keys, passwords, or `.env` contents appear in any recorded frame.
   - Live demo operated cleanly against `.env` configuration (`gemini-3.5-flash-lite`) without modifying application source code (`app.py`, `src/*.py`, `tests/*.py`).
   - Background Streamlit server started for capture (`task-704`) was cleanly terminated after verification.

---

## 4. Verdict

`presentation/IntelliAssist_AI_Final_Demo.mp4` is **verified and ready for LaunchED AI/ML internship capstone submission** (`1920x1080`, `30 fps`, `H.264 + AAC`, `6m 12s`, synchronized English narration, live Streamlit + `gemini-3.5-flash-lite` RAG outputs, citations, summarisation, sentiment/intent analysis, and insights dashboard).
