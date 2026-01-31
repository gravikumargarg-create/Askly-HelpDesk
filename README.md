# Askly — Smart HelpDesk Assistant

**RAG-powered • Context-aware • Source-grounded • Coding Ninjas GenAI Project**

Askly is a Retrieval-Augmented Generation (RAG) helpdesk assistant that turns enterprise documentation (policies, FAQs, wikis) into conversational, multi-turn support. Every answer is grounded in your docs, with visible sources.

---

## Project Overview

**Problem:** Traditional helpdesks give rigid, one-off answers; knowledge is scattered; support teams are overloaded; and users waste time searching PDFs or waiting for agents.

**Approach:** Askly uses **RAG** to:
- **Understand context** — Multi-turn conversations (e.g. "How do I apply for medical leave?" → "And what about sick leave?")
- **Retrieve accurately** — Hybrid dense (FAISS) + sparse (BM25) retrieval with reranking
- **Answer transparently** — Every response cites source documents and snippets
- **Support proactively** — Suggests related help (e.g. "Would you also like guidance on 2FA?")
- **Detect gaps** — When docs don’t have the answer, escalates instead of guessing

---

## Key Features

- **Context-aware assistance** — Remembers conversation for natural follow-up questions
- **Hybrid retrieval** — Dense (FAISS / embeddings) + sparse (BM25), merged with RRF
- **Source transparency** — Each answer shows which document and snippet it came from
- **Proactive support** — Suggests next steps or related resources after resolving a query
- **Gap detection** — "I couldn’t find this in the knowledge base" and escalation
- **Streamlit chat UI** — Simple chat interface with expandable source citations

---

## Tech Stack

- **Python 3.12+**
- **Gemini API** (LLM backbone)
- **FAISS** (vector store for dense retrieval)
- **BM25** (sparse retrieval via `rank_bm25`)
- **Sentence-transformers** (embeddings for FAISS)
- **Streamlit** (UI)
- **Pydantic** (schema validation)
- **python-dotenv** (environment config)

---

## Setup Instructions

### 1. Clone or download

```bash
git clone <your-repo-url>
cd Askly
```

### 2. Virtual environment (recommended)

```bash
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate   # macOS/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. API key

- Copy `.env.example` to `.env`
- Get a [Gemini API key](https://makersuite.google.com/app/apikey)
- Set: `GEMINI_API_KEY=your_key`

### 5. Run the app

```bash
streamlit run app.py
```

- On first run, click **"Build search index (first run)"** to load `knowledge_base/` and build FAISS + BM25 indexes.
- Then ask questions (e.g. *"How do I apply for medical leave?"*, *"How do I reset my password?"*).

### 6. Add your own docs

- Put `.md` (or extend the loader for `.txt`) files in **`knowledge_base/`**.
- Re-run **"Build search index"** (or delete `faiss_index/` and restart) to re-index.

---

## Demo

*(Add a screenshot or short GIF here: chat with a question, follow-up, and sources expanded.)*

Example:  
1. User: "How do I apply for medical leave?"  
2. Askly: Answer + source (e.g. HR Handbook, Section 5.1).  
3. User: "And what about sick leave?"  
4. Askly: Context-aware answer + source.  
5. Expand "Sources" to see grounded snippets.

---

## Repository Structure

```
Askly/
├── app.py              # Streamlit chat UI
├── config.py           # Config and env
├── ingest.py           # Load docs, chunk, build FAISS + BM25
├── retrieval.py        # Hybrid retrieve (FAISS + BM25, RRF)
├── chain.py            # RAG: context-aware answer + sources + proactive
├── knowledge_base/      # Enterprise docs (.md)
│   ├── hr_handbook.md
│   ├── account_security.md
│   └── faq.md
├── faiss_index/        # Created on first run (do not commit if large)
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Learning Outcomes (Coding Ninjas)

By building Askly you practice:

- Designing RAG pipelines with dense and sparse retrieval
- Implementing hybrid retrieval and reranking (RRF)
- Building context-aware, multi-turn support
- Proactive retrieval and guided assistance
- Gap detection and escalation
- Transparent, source-grounded answers

---

*Askly — Smart HelpDesk Assistant. Happy building and happy learning!*
