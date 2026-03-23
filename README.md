# MultiPDF Chat App

A Streamlit-based Retrieval-Augmented Generation (RAG) application that lets you upload multiple PDF files and chat with their contents.  
The app extracts text from PDFs, splits content into chunks, stores embeddings in a FAISS vector index, and answers questions using an OpenAI chat model with retrieval context.

## What This Project Does

- Upload one or many PDF files in a Streamlit sidebar.
- Build a searchable vector index from extracted PDF text.
- Ask natural-language questions about the uploaded documents.
- Save chat sessions and message history in a local SQLite database.
- Re-open recent chat sessions and continue conversations.

## Core Tech Stack

- **UI/App Framework:** Streamlit
- **LLM + Embeddings:** OpenAI via LangChain (`ChatOpenAI`, `OpenAIEmbeddings`)
- **Document Parsing:** `pypdf`
- **Text Chunking:** `RecursiveCharacterTextSplitter`
- **Vector Store:** FAISS
- **Persistence:** SQLite via SQLAlchemy ORM

## How It Works (Architecture)

1. **PDF Ingestion**
   - Uploaded PDFs are read with `PdfReader`.
   - Text from all pages is concatenated.

2. **Text Chunking**
   - Text is split into overlapping chunks (`chunk_size=1000`, `chunk_overlap=200`) for better retrieval quality.

3. **Embedding + Indexing**
   - Chunks are embedded using `text-embedding-3-small`.
   - A FAISS index is created and saved locally under `data/indexes/session_<id>`.

4. **Question Answering**
   - User question retrieves relevant chunks from FAISS.
   - Retrieved context is passed to `gpt-4o-mini` using a strict prompt:
     - answer using provided context only
     - respond with uncertainty if context does not contain the answer

5. **Session Persistence**
   - Chat sessions and messages are stored in SQLite (`data/app.db`).
   - Session-to-index mapping is stored in `indexes` metadata table.

## Project Structure

```text
.
|- app.py             # Streamlit UI, PDF processing, retrieval, chat flow
|- db.py              # SQLAlchemy models and database initialization
|- htmlTemplates.py   # Legacy HTML/CSS templates (currently not used by app.py)
|- requirements.txt   # Python dependencies
|- .env.example       # Environment variable template
`- data/
   |- app.db          # Local SQLite DB (gitignored)
   |- uploads/        # Uploaded PDFs (gitignored)
   `- indexes/        # FAISS indexes (gitignored)
```

## Database Model Overview

- `Document`: uploaded file metadata (`filename`, `file_path`, `uploaded_at`)
- `ChatSession`: one logical chat thread (`started_at`)
- `Message`: per-message record (`session_id`, `role`, `content`, `created_at`)
- `IndexMeta`: links a session to its FAISS index path and embedding model

## Setup

### 1) Clone and enter project

```bash
git clone https://github.com/mehulnikumbh19/multipdf-chat-app.git
cd multipdf-chat-app
```

### 2) Create and activate virtual environment

Windows (PowerShell):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
```

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

### 4) Configure environment variables

Create `.env` in the project root:

```env
OPENAI_API_KEY=your_api_key_here
```

> Keep `.env` private. It is intentionally ignored by Git.

### 5) Run app

```bash
python -m streamlit run app.py
```

## Usage Flow

1. Start the app.
2. Upload PDFs from the sidebar.
3. Click **Process** to build index and initialize a session.
4. Ask questions in the chat input.
5. Use **Load selected session** to reopen prior sessions.

## Privacy and Security Notes

- `OPENAI_API_KEY` is loaded from `.env` and should never be committed.
- Local artifacts that may contain private content are ignored by Git:
  - `data/app.db`
  - `data/uploads/`
  - `data/indexes/`
- The repository includes only `.env.example` as a placeholder.

## Current Limitations / Improvement Ideas

- No source-citation display for retrieved chunks.
- Retrieval prompt is simple and can be expanded for better guardrails.
- No authentication or per-user workspace separation.
- `htmlTemplates.py` appears unused and could be removed or integrated.
- Dependency versions are not pinned for reproducibility.

## Troubleshooting

- **`OPENAI_API_KEY missing`**: verify `.env` exists and app is restarted.
- **No answer quality / hallucinations**: ensure PDFs contain extractable text and were successfully processed.
- **No extractable text found**: scanned/image PDFs may need OCR before upload.

## License

No license file is currently included. Add one (for example MIT) if you plan to share or accept external contributions.
