"""
RAG AI Assistant
PDF/TXT ingestion, local Hugging Face embeddings, FAISS persistence,
Gemini 3.8 Flash answers, document summaries, and source display.

Run: python -m streamlit run app.py
"""

import json
import os
import shutil
from pathlib import Path
from typing import List

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.summarize import load_summarize_chain


# ------------------------------ Configuration ------------------------------

load_dotenv()
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FAISS_DIR = BASE_DIR / "faiss_index"
MANIFEST_PATH = FAISS_DIR / "manifest.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Tried in order. gemini-3.8-flash and gemini-flash-latest often return
# HTTP 503 when Google is busy; these three answered successfully.
LLM_MODELS = (
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
)
LLM_MODEL = LLM_MODELS[0]
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 4
MAX_SUMMARY_CHUNKS = 30

DATA_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="RAG AI Assistant", page_icon="🤖", layout="wide")
st.title("🤖 RAG AI Assistant")
st.caption(
    "Ask questions about your PDF and TXT files. Embeddings run locally; "
    "Gemini is used for answer generation and summarization."
)


# ------------------------------ Model setup ---------------------------------

@st.cache_resource(show_spinner="Loading local embedding model...")
def get_embeddings():
    """Local embeddings: no Gemini embedding requests or embedding quota."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )


def _message_text(content) -> str:
    """Gemini 3 replies are often a list of content blocks, not a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        text = "\n".join(part for part in parts if part).strip()
        if text:
            return text
    return str(content)


@st.cache_resource
def get_llm(model_name: str):
    """Initialize one Gemini model using the key in .env."""
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "GOOGLE_API_KEY is missing. Add GOOGLE_API_KEY=your_key to .env "
            "in the project folder, then restart Streamlit."
        )
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.2,
        max_retries=1,
    )


def _call_models(action):
    """Run action(model_name) and try the next model if Gemini is busy."""
    errors = []
    for model_name in LLM_MODELS:
        try:
            return action(model_name)
        except Exception as exc:
            errors.append(f"{model_name}: {exc}")
    raise RuntimeError("All Gemini models failed. " + " | ".join(errors))


# ------------------------------ Documents -----------------------------------

def list_documents() -> List[Path]:
    return sorted(
        p for p in DATA_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".pdf", ".txt"}
    )


def load_one_document(path: Path) -> List[Document]:
    if path.suffix.lower() == ".pdf":
        docs = PyPDFLoader(str(path)).load()
    elif path.suffix.lower() == ".txt":
        try:
            docs = TextLoader(
                str(path), encoding="utf-8", autodetect_encoding=True
            ).load()
        except TypeError:
            docs = TextLoader(str(path), encoding="utf-8").load()
    else:
        return []

    source = str(path.relative_to(BASE_DIR))
    for doc in docs:
        doc.metadata["source"] = source
        doc.metadata["file_name"] = path.name
        if path.suffix.lower() == ".pdf":
            page = doc.metadata.get("page")
            if isinstance(page, int):
                doc.metadata["page_number"] = page + 1
    return docs


def load_all_documents() -> List[Document]:
    paths = list_documents()
    docs: List[Document] = []
    progress = st.progress(0, text="Loading documents...")
    for i, path in enumerate(paths, start=1):
        try:
            docs.extend(load_one_document(path))
        except Exception as exc:
            st.warning(f"Could not load {path.name}: {exc}")
        progress.progress(i / max(len(paths), 1), text=f"Loading {path.name}")
    progress.empty()
    return docs


def split_documents(documents: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    return splitter.split_documents(documents)


# ------------------------------ FAISS index ---------------------------------

def current_manifest() -> list:
    """Detect added, removed, or modified source files."""
    items = []
    for path in list_documents():
        stat = path.stat()
        items.append({
            "path": str(path.relative_to(BASE_DIR)),
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        })
    return items


def index_is_current() -> bool:
    if not (FAISS_DIR / "index.faiss").exists() or not MANIFEST_PATH.exists():
        return False
    try:
        saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return saved == current_manifest()
    except (OSError, json.JSONDecodeError):
        return False


@st.cache_resource(show_spinner=False)
def initialize_vector_db():
    """Load a matching saved index or build a new one from data/."""
    if not list_documents():
        return None

    embeddings = get_embeddings()

    if index_is_current():
        try:
            # Only load an index created locally by this application.
            return FAISS.load_local(
                str(FAISS_DIR),
                embeddings,
                allow_dangerous_deserialization=True,
            )
        except Exception as exc:
            st.warning(f"Saved FAISS index could not be loaded; rebuilding: {exc}")

    documents = load_all_documents()
    if not documents:
        return None

    chunks = split_documents(documents)
    if not chunks:
        return None

    st.info(f"Generating local embeddings for {len(chunks)} chunks...")
    store = FAISS.from_documents(chunks, embeddings)

    if FAISS_DIR.exists():
        shutil.rmtree(FAISS_DIR)
    store.save_local(str(FAISS_DIR))
    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(current_manifest(), indent=2),
        encoding="utf-8",
    )
    st.success(f"FAISS index created successfully with {len(chunks)} chunks.")
    return store


def rebuild_knowledge_base():
    if FAISS_DIR.exists():
        shutil.rmtree(FAISS_DIR)
    initialize_vector_db.clear()
    get_rag_chain.clear()
    st.session_state.pop("messages", None)


# ------------------------------ RAG chain -----------------------------------

@st.cache_resource(show_spinner=False)
def get_rag_chain(_vector_store, model_name: str):
    llm = get_llm(model_name)
    retriever = _vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )

    system_prompt = """
You are a careful document question-answering assistant.
Answer using only the retrieved context below.
- Do not use outside knowledge to fill gaps.
- If the answer is absent, say: "I couldn't find that information
  in the uploaded documents."
- Be clear and concise.
- Do not invent facts.

Retrieved context:
{context}
"""
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    document_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, document_chain)


# ------------------------------ Summarization -------------------------------

def summarize_document(path: Path) -> str:
    docs = load_one_document(path)
    if not docs:
        raise ValueError("No readable text was found in this document.")

    chunks = split_documents(docs)
    if not chunks:
        raise ValueError("No text chunks were created.")

    if len(chunks) > MAX_SUMMARY_CHUNKS:
        chunks = chunks[:MAX_SUMMARY_CHUNKS]
        st.warning(
            f"Large document: summarizing the first {MAX_SUMMARY_CHUNKS} "
            "chunks to keep the request manageable."
        )

    def _summarize(model_name: str) -> str:
        chain = load_summarize_chain(get_llm(model_name), chain_type="map_reduce")
        result = chain.invoke({"input_documents": chunks})
        return _message_text(
            result.get("output_text", "The model returned an empty summary.")
        )

    return _call_models(_summarize)


# ------------------------------ Sidebar UI ----------------------------------

with st.sidebar:
    st.header("📄 Document Management")
    st.caption("Documents are stored locally in the data/ folder.")

    existing_files = list_documents()
    if existing_files:
        selected_file = st.selectbox(
            "Select a document to summarize",
            existing_files,
            format_func=lambda p: str(p.relative_to(DATA_DIR)),
        )
        if st.button("Generate Summary", use_container_width=True):
            with st.spinner("Summarizing with Gemini..."):
                try:
                    st.session_state["latest_summary"] = summarize_document(
                        selected_file
                    )
                    st.session_state["summary_name"] = selected_file.name
                except Exception as exc:
                    st.error(f"Summary failed: {exc}")
    else:
        st.info("No PDF or TXT files found yet.")

    if st.session_state.get("latest_summary"):
        st.markdown("### Document Summary")
        st.caption(st.session_state.get("summary_name", ""))
        st.write(st.session_state["latest_summary"])

    st.divider()
    st.subheader("📤 Upload documents")
    uploads = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )

    if st.button(
        "Save uploads and rebuild index",
        disabled=not uploads,
        use_container_width=True,
    ):
        count = 0
        for uploaded in uploads or []:
            safe_name = Path(uploaded.name).name
            (DATA_DIR / safe_name).write_bytes(uploaded.getvalue())
            count += 1
        rebuild_knowledge_base()
        st.success(f"Saved {count} file(s). Rebuilding the knowledge base...")
        st.rerun()

    st.divider()
    if st.button("🔄 Rebuild knowledge base", use_container_width=True):
        rebuild_knowledge_base()
        st.rerun()

    if st.button("🧹 Clear chat history", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

    st.caption(f"Embeddings: {EMBEDDING_MODEL}")
    st.caption(f"Answer model: {LLM_MODEL}")


# ------------------------------ Main chat -----------------------------------

try:
    with st.spinner("Preparing the document knowledge base..."):
        vector_store = initialize_vector_db()
except Exception as exc:
    st.error(f"Knowledge base initialization failed: {exc}")
    st.stop()

if vector_store is None:
    st.info("Upload PDF or TXT documents in the sidebar to create your knowledge base.")
    st.stop()

try:
    get_llm(LLM_MODEL)
except Exception as exc:
    st.error(f"Could not initialize the Gemini RAG chain: {exc}")
    st.stop()

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("📚 Retrieved sources"):
                for source in message["sources"]:
                    st.markdown(f"- `{source}`")

question = st.chat_input("Ask a question about your documents...")

if question:
    st.session_state["messages"].append({
        "role": "user",
        "content": question,
    })
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating an answer..."):
            try:
                response = _call_models(
                    lambda model_name: get_rag_chain(
                        vector_store, model_name
                    ).invoke({"input": question})
                )
                answer = _message_text(
                    response.get("answer", "No answer was returned.")
                )

                sources = []
                seen = set()
                for doc in response.get("context", []):
                    source = doc.metadata.get("source", "Unknown source")
                    page = doc.metadata.get("page_number")
                    label = f"{source} (page {page})" if page else source
                    if label not in seen:
                        seen.add(label)
                        sources.append(label)

                st.markdown(answer)
                if sources:
                    with st.expander("📚 Retrieved sources"):
                        for source in sources:
                            st.markdown(f"- `{source}`")

                st.session_state["messages"].append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                })
            except Exception as exc:
                st.error(
                    "Answer generation failed. Check your Gemini API key, "
                    f"model access, and quota. Details: {exc}"
                )
