"""Document loading, FAISS retrieval, and Gemini answers."""

from __future__ import annotations

import json
import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Iterator

from dotenv import load_dotenv
from langchain_classic.chains.summarize import load_summarize_chain
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
logger = logging.getLogger("rag")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FAISS_DIR = BASE_DIR / "faiss_index"
MANIFEST_PATH = FAISS_DIR / "manifest.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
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
ALLOWED_SUFFIXES = {".pdf", ".txt", ".md", ".csv"}

DATA_DIR.mkdir(parents=True, exist_ok=True)

FLEXIBLE_PROMPT = """You are a helpful chat assistant.
You can hold a normal conversation, answer general questions, and help with follow-ups.
When document passages are provided, use them for questions about those files.
- If a passage answers the question, base that part of the reply on it and mention the source file.
- If the passages are not relevant, ignore them and answer from general knowledge.
- Do not invent details about the uploaded files.
- Be clear and natural.

Document passages:
{context}
"""

DOCUMENTS_ONLY_PROMPT = """You are a careful document assistant.
Answer using only the retrieved context below.
Use the conversation only to understand follow-up questions.
- Do not use outside knowledge to fill gaps.
- If the answer is absent, say: "I couldn't find that information in the uploaded documents."
- Be clear and concise.
- Do not invent facts.

Retrieved context:
{context}
"""


def message_text(content) -> str:
    """Gemini replies are often a list of content blocks, not a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return ""


def safe_filename(name: str) -> str:
    base = Path(name).name.strip()
    suffix = Path(base).suffix.lower()
    if not base or base in {".", ".."} or suffix not in ALLOWED_SUFFIXES:
        raise ValueError("Only PDF, TXT, Markdown, and CSV files are allowed.")
    return base


class KnowledgeBase:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._embeddings: HuggingFaceEmbeddings | None = None
        self._llms: dict[str, ChatGoogleGenerativeAI] = {}
        self._store: FAISS | None = None
        self.indexing = False
        self.error: str | None = None
        self.load_warnings: list[str] = []

    def embeddings(self) -> HuggingFaceEmbeddings:
        if self._embeddings is None:
            self._embeddings = HuggingFaceEmbeddings(
                model_name=EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
            )
        return self._embeddings

    def llm(self, model_name: str) -> ChatGoogleGenerativeAI:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing. Add it to the .env file in the project folder."
            )
        if model_name not in self._llms:
            self._llms[model_name] = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=api_key,
                temperature=0.2,
                max_retries=1,
            )
        return self._llms[model_name]

    def list_documents(self) -> list[Path]:
        return sorted(
            path
            for path in DATA_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() in ALLOWED_SUFFIXES
        )

    def document_records(self) -> list[dict]:
        records = []
        for path in self.list_documents():
            stat = path.stat()
            records.append(
                {
                    "name": path.name,
                    "path": str(path.relative_to(BASE_DIR)),
                    "size": stat.st_size,
                    "suffix": path.suffix.lower(),
                }
            )
        return records

    def status(self) -> dict:
        store = self._store
        chunks = None
        if store is not None:
            chunks = int(getattr(store.index, "ntotal", 0))
        return {
            "ready": not self.indexing and self.error is None,
            "indexing": self.indexing,
            "error": self.error,
            "warnings": self.load_warnings,
            "documents": self.document_records(),
            "chunk_count": chunks,
            "model": LLM_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "has_index": store is not None,
        }

    def warmup(self) -> None:
        try:
            self.ensure_store()
        except Exception:
            logger.exception("Knowledge base warmup failed")

    def ensure_store(self) -> FAISS | None:
        with self._lock:
            if self._store is not None and self._index_is_current():
                return self._store
            self.indexing = True
            self.error = None
            try:
                self._store = self._load_or_build()
                return self._store
            except Exception as exc:
                self._store = None
                self.error = str(exc)
                raise
            finally:
                self.indexing = False

    def rebuild(self) -> dict:
        with self._lock:
            self.indexing = True
            self.error = None
            self._store = None
            try:
                if FAISS_DIR.exists():
                    shutil.rmtree(FAISS_DIR)
                self._store = self._load_or_build()
            except Exception as exc:
                self.error = str(exc)
                raise
            finally:
                self.indexing = False
        return self.status()

    def save_uploads(self, files: list[tuple[str, bytes]]) -> list[str]:
        saved = []
        for name, data in files:
            safe = safe_filename(name)
            (DATA_DIR / safe).write_bytes(data)
            saved.append(safe)
        self.rebuild()
        return saved

    def delete_document(self, name: str) -> None:
        safe = safe_filename(name)
        path = DATA_DIR / safe
        if not path.is_file():
            raise FileNotFoundError(f"{safe} was not found.")
        path.unlink()
        self.rebuild()

    def summarize(self, name: str) -> dict:
        safe = safe_filename(name)
        path = DATA_DIR / safe
        if not path.is_file():
            raise FileNotFoundError(f"{safe} was not found.")
        docs = self._load_one(path)
        if not docs:
            raise ValueError("No readable text was found in this document.")
        chunks = self._split(docs)
        if not chunks:
            raise ValueError("No text chunks were created.")
        truncated = len(chunks) > MAX_SUMMARY_CHUNKS
        if truncated:
            chunks = chunks[:MAX_SUMMARY_CHUNKS]

        errors = []
        for model_name in LLM_MODELS:
            try:
                chain = load_summarize_chain(self.llm(model_name), chain_type="map_reduce")
                result = chain.invoke({"input_documents": chunks})
                summary = message_text(
                    result.get("output_text", "The model returned an empty summary.")
                )
                if truncated:
                    summary += (
                        f"\n\n(Summary covers the first {MAX_SUMMARY_CHUNKS} chunks.)"
                    )
                return {"name": safe, "summary": summary, "model": model_name}
            except Exception as exc:
                errors.append(f"{model_name}: {exc}")
        raise RuntimeError("All Gemini models failed. " + " | ".join(errors))

    def stream_answer(
        self, question: str, history: list[dict], documents_only: bool = False
    ) -> Iterator[str]:
        store = self.ensure_store()
        docs: list[Document] = []
        if store is not None:
            docs = store.similarity_search(question, k=TOP_K)
        elif documents_only:
            yield _sse(
                {
                    "type": "error",
                    "message": "Upload a document before asking a question in Documents only mode.",
                }
            )
            return

        if documents_only and docs:
            yield _sse({"type": "sources", "sources": _source_labels(docs)})

        messages = _chat_messages(question, history, docs, documents_only)
        errors = []
        for model_name in LLM_MODELS:
            sent = False
            try:
                for chunk in self.llm(model_name).stream(messages):
                    text = message_text(getattr(chunk, "content", ""))
                    if not text:
                        continue
                    sent = True
                    yield _sse({"type": "token", "text": text})
                yield _sse({"type": "done", "model": model_name})
                return
            except Exception as exc:
                if sent:
                    yield _sse(
                        {
                            "type": "error",
                            "message": f"{model_name} stopped while answering: {exc}",
                        }
                    )
                    return
                errors.append(f"{model_name}: {exc}")
                logger.warning("Model %s failed before streaming: %s", model_name, exc)

        yield _sse(
            {
                "type": "error",
                "message": "All Gemini models failed. " + " | ".join(errors),
            }
        )

    def _manifest(self) -> list[dict]:
        items = []
        for path in self.list_documents():
            stat = path.stat()
            items.append(
                {
                    "path": str(path.relative_to(BASE_DIR)),
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
            )
        return items

    def _index_is_current(self) -> bool:
        if not (FAISS_DIR / "index.faiss").exists() or not MANIFEST_PATH.exists():
            return False
        try:
            saved = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        return saved == self._manifest()

    def _load_or_build(self) -> FAISS | None:
        documents = self.list_documents()
        if not documents:
            return None
        embeddings = self.embeddings()
        if self._index_is_current():
            return FAISS.load_local(
                str(FAISS_DIR),
                embeddings,
                allow_dangerous_deserialization=True,
            )

        loaded: list[Document] = []
        self.load_warnings = []
        for path in documents:
            try:
                loaded.extend(self._load_one(path))
            except Exception as exc:
                self.load_warnings.append(f"{path.name}: {exc}")
                logger.warning("Could not load %s: %s", path.name, exc)
        chunks = self._split(loaded)
        if not chunks:
            return None

        store = FAISS.from_documents(chunks, embeddings)
        if FAISS_DIR.exists():
            shutil.rmtree(FAISS_DIR)
        store.save_local(str(FAISS_DIR))
        MANIFEST_PATH.write_text(
            json.dumps(self._manifest(), indent=2),
            encoding="utf-8",
        )
        return store

    def _load_one(self, path: Path) -> list[Document]:
        if path.suffix.lower() == ".pdf":
            docs = PyPDFLoader(str(path)).load()
        elif path.suffix.lower() in {".txt", ".md", ".csv"}:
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

    def _split(self, documents: list[Document]) -> list[Document]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
            add_start_index=True,
        )
        return splitter.split_documents(documents)


def _source_labels(docs: list[Document]) -> list[str]:
    sources = []
    seen = set()
    for doc in docs:
        source = doc.metadata.get("source", "Unknown source")
        page = doc.metadata.get("page_number")
        label = f"{source} (page {page})" if page else str(source)
        if label not in seen:
            seen.add(label)
            sources.append(label)
    return sources


def _chat_messages(
    question: str,
    history: list[dict],
    docs: list[Document],
    documents_only: bool,
) -> list:
    blocks = []
    for doc in docs:
        label = _source_labels([doc])[0]
        blocks.append(f"[{label}]\n{doc.page_content}")
    context = "\n\n".join(blocks) if blocks else "(no documents are loaded)"
    prompt = DOCUMENTS_ONLY_PROMPT if documents_only else FLEXIBLE_PROMPT
    messages: list = [SystemMessage(content=prompt.replace("{context}", context))]
    for turn in history[-8:]:
        content = str(turn.get("content", "")).strip()
        if not content:
            continue
        if turn.get("role") == "assistant":
            messages.append(AIMessage(content=content))
        else:
            messages.append(HumanMessage(content=content))
    messages.append(HumanMessage(content=question))
    return messages


def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


knowledge_base = KnowledgeBase()
