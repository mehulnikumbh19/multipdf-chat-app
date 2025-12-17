import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# ---- DB imports ----
from db import (
    init_db,
    SessionLocal,
    Document,
    ChatSession,
    Message,
    IndexMeta,
)

# ---- Init DB and folders ----
init_db()

UPLOAD_DIR = Path("data") / "uploads"
INDEX_DIR = Path("data") / "indexes"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
INDEX_DIR.mkdir(parents=True, exist_ok=True)


# ---------- PDF TEXT EXTRACTION ----------

def extract_text_from_pdfs(uploaded_files) -> str:
    text = ""
    for f in uploaded_files:
        reader = PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text:
                text += page_text + "\n"
    return text


def split_text(text: str):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n", " ", ""],
    )
    return splitter.split_text(text)


# ---------- VECTOR STORE HELPERS ----------

def build_vectorstore(chunks, api_key: str):
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key,
    )
    return FAISS.from_texts(chunks, embeddings)


def load_vectorstore_for_session(session_id: int, api_key: str):
    """Load FAISS index from disk for an existing chat session."""
    db = SessionLocal()
    try:
        index_meta = db.query(IndexMeta).filter(IndexMeta.session_id == session_id).first()
    finally:
        db.close()

    if not index_meta:
        st.error("No index metadata found for this session.")
        return None

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=api_key,
    )

    vs = FAISS.load_local(
        index_meta.faiss_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vs


# ---------- CONVERSATION CHAIN ----------

def build_conv_chain(vs, api_key: str, chat_session_id: int):
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0,
        api_key=api_key,
    )
    retriever = vs.as_retriever()

    system_prompt = (
        "You are a helpful assistant. Answer the user's question using only "
        "the provided context from the documents. If the answer is not in the "
        "context, say you do not know."
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ]
    )

    chain = prompt | llm | StrOutputParser()

    class SimpleConversation:
        def __init__(self, session_id: int, initial_history=None):
            self.history = initial_history or []
            self.session_id = session_id

        def __call__(self, inputs):
            question = inputs["question"]

            # 1) Retrieve relevant docs
            docs = retriever.invoke(question)
            context = "\n\n".join(d.page_content for d in docs)

            # 2) Get answer from LLM
            answer = chain.invoke({"question": question, "context": context})

            # 3) Update in-memory history
            self.history.append(HumanMessage(content=question))
            self.history.append(AIMessage(content=answer))

            # 4) Persist messages in DB
            db = SessionLocal()
            try:
                db.add(
                    Message(
                        session_id=self.session_id,
                        role="user",
                        content=question,
                    )
                )
                db.add(
                    Message(
                        session_id=self.session_id,
                        role="assistant",
                        content=answer,
                    )
                )
                db.commit()
            finally:
                db.close()

            return {
                "chat_history": self.history,
                "answer": answer,
            }

    return SimpleConversation(chat_session_id)


# ---------- CHAT HISTORY HELPERS ----------

def get_session_history_from_db(session_id: int):
    """Fetch chat history (as LangChain messages) from the DB."""
    db = SessionLocal()
    try:
        msgs = (
            db.query(Message)
            .filter(Message.session_id == session_id)
            .order_by(Message.created_at.asc(), Message.id.asc())
            .all()
        )
    finally:
        db.close()

    history = []
    for m in msgs:
        if m.role == "user":
            history.append(HumanMessage(content=m.content))
        else:
            history.append(AIMessage(content=m.content))
    return history


def get_recent_sessions(limit: int = 10):
    """Return recent ChatSession objects for the sidebar selector."""
    db = SessionLocal()
    try:
        sessions = (
            db.query(ChatSession)
            .order_by(ChatSession.started_at.desc(), ChatSession.id.desc())
            .limit(limit)
            .all()
        )
    finally:
        db.close()
    return sessions


def show_chat(history):
    """Render the full chat history in the Streamlit chat UI."""
    for msg in history:
        role = "user" if isinstance(msg, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.write(msg.content)


# ---------- STREAMLIT APP ----------

load_dotenv()
st.set_page_config(page_title="Chat with multiple PDFs", page_icon="📚")

if "conversation" not in st.session_state:
    st.session_state.conversation = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chat_session_id" not in st.session_state:
    st.session_state.chat_session_id = None

st.header("Chat with multiple PDFs 📚")
st.write("Upload PDFs in the sidebar, click **Process**, then ask a question.")

with st.sidebar:
    st.subheader("Chat history")

    # --- List recent sessions in a dropdown ---
    sessions = get_recent_sessions()
    session_labels = ["➕ New chat session"]
    session_id_map = {0: None}
    for idx, s in enumerate(sessions, start=1):
        label = f"Session {s.id} – {s.started_at.strftime('%Y-%m-%d %H:%M')}"
        session_labels.append(label)
        session_id_map[idx] = s.id

    selected_index = st.selectbox(
        "Select previous chat:", options=range(len(session_labels)), format_func=lambda i: session_labels[i]
    )

    load_existing = st.button("Load selected session")

    # --- Document upload / new processing section ---
    st.subheader("Your documents")
    files = st.file_uploader(
        "Upload your PDFs here and click 'Process'",
        type=["pdf"],
        accept_multiple_files=True,
    )
    process = st.button("Process")

    # --- Load existing session logic ---
    if load_existing and selected_index != 0:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            st.error("OPENAI_API_KEY missing. Add it to a .env file and restart.")
        else:
            chosen_session_id = session_id_map[selected_index]
            vs = load_vectorstore_for_session(chosen_session_id, api_key)
            if vs is not None:
                history = get_session_history_from_db(chosen_session_id)
                st.session_state.chat_session_id = chosen_session_id
                st.session_state.conversation = build_conv_chain(
                    vs, api_key, chosen_session_id
                )
                st.session_state.chat_history = history
                st.success(f"Loaded chat session {chosen_session_id}.")

    # --- New processing logic ---
    if process:
        if not files:
            st.warning("Please upload at least one PDF.")
        else:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                st.error("OPENAI_API_KEY missing. Add it to a .env file and restart.")
            else:
                with st.spinner("Processing PDFs (extracting, chunking, indexing)…"):
                    raw_text = extract_text_from_pdfs(files)
                    if not raw_text.strip():
                        st.error("No extractable text found in the uploaded PDFs.")
                    else:
                        db = SessionLocal()
                        try:
                            # --- 1) Create chat session ---
                            chat_session = ChatSession()
                            db.add(chat_session)
                            db.commit()
                            db.refresh(chat_session)

                            # Store ID before closing the session
                            chat_session_id = chat_session.id

                            # --- 2) Save uploaded PDFs to disk + DB ---
                            for uploaded in files:
                                save_path = UPLOAD_DIR / f"{chat_session_id}_{uploaded.name}"
                                with open(save_path, "wb") as f:
                                    f.write(uploaded.getbuffer())

                                doc = Document(
                                    filename=uploaded.name,
                                    file_path=str(save_path),
                                )
                                db.add(doc)
                            db.commit()

                            # --- 3) Build vector store ---
                            chunks = split_text(raw_text)
                            vs = build_vectorstore(chunks, api_key)

                            # --- 4) Save FAISS index location in DB ---
                            index_path = INDEX_DIR / f"session_{chat_session_id}"
                            vs.save_local(str(index_path))

                            index_meta = IndexMeta(
                                session_id=chat_session_id,
                                faiss_path=str(index_path),
                                embedding_model="text-embedding-3-small",
                            )
                            db.add(index_meta)
                            db.commit()
                        finally:
                            db.close()

                        # --- 5) Store session info in Streamlit state ---
                        st.session_state.chat_session_id = chat_session_id
                        st.session_state.conversation = build_conv_chain(
                            vs, api_key, chat_session_id
                        )
                        st.session_state.chat_history = []

                        st.success("Ready! Ask questions in the main panel.")
                        with st.expander("Preview extracted text"):
                            st.text_area("Text", raw_text[:5000], height=250)

# --- Handle new user input ---
prompt = st.chat_input("Ask a question about your documents…")

if prompt:
    if st.session_state.conversation is None:
        st.warning("Please upload and process PDFs first or load a previous session.")
    else:
        with st.spinner("Thinking…"):
            resp = st.session_state.conversation({"question": prompt})
        st.session_state.chat_history = resp["chat_history"]

# --- Always show full chat history ONCE ---
if st.session_state.chat_history:
    show_chat(st.session_state.chat_history)
