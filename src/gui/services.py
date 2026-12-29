"""
Service layer: the ONLY module the GUI calls for anything backend-related.
Wired to Extraction, LateChunking, VectorStore, and RAGPipeline.
"""
import os
import sys
# Parse custom endpoint URLs safely.
from urllib.parse import urlparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

STUB_MODE = False

# Require HTTPS for remote LLM endpoints; allow HTTP only on loopback.
def validate_base_url(base_url, provider = ""):
    """Validate a user-supplied API base URL to stop cleartext key transmission."""
    raw = (base_url or "").strip()
    if not raw:
        if provider.startswith("Custom"):
            raise ValueError("Custom endpoint requires an https:// URL.")
        return ""
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Endpoint URL must be a valid http(s) URL.")
    if parsed.username or parsed.password:
        raise ValueError("Endpoint URL must not contain embedded credentials.")
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "http" and host not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError(
            "Plain HTTP endpoints are blocked because the API key would be sent unencrypted. "
            "Use HTTPS (HTTP is allowed only for localhost)."
        )
    return raw.rstrip("/")

# ---------------------------------------------------------------- data models


@dataclass
class DocInfo:
    path: str
    name: str
    pages: int = 0
    chunks: int = 0
    # Stable content-hash collection id for path-alias selection.
    doc_id: str = ""


@dataclass
class MCQ:
    question: str
    options: list
    answer_index: int
    explanation: str = ""
    difficulty: str = "Medium"
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    source_chunk: str = ""
    flagged: bool = False
    difficulty_mismatch: bool = False


@dataclass
class GenOptions:
    n: int = 10
    difficulty: str = "Mixed"
    retrieval: str = "Windowed late chunking"
    topic: str = ""
    n_options: int = 4
    subject: str = ""   # new: optional subject name for taxonomy selection


@dataclass
class LLMConfig:
    provider: str
    model: str
    base_url: str = ""
    api_key: str = ""


# ---------------------------------------------------------------- static config

PROVIDERS = {
    "Groq": {
        "models": [
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-20b",
        ],
        "env": "GROQ_API_KEY",
        "custom_url": False,
        "hint": "gsk_...",
    },
    # Not implemented in generate_mcqs / test_connection yet.
    # "Anthropic": {
    #     "models": ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"],
    #     "env": "ANTHROPIC_API_KEY",
    #     "custom_url": False,
    #     "hint": "sk-ant-...",
    # },
    # generate_mcqs only supports Groq; hide providers that fail at generation time.
    # "OpenAI": {
    #     "models": ["gpt-4o", "gpt-4o-mini"],
    #     "env": "OPENAI_API_KEY",
    #     "custom_url": False,
    #     "hint": "sk-...",
    # },
    # Not implemented in generate_mcqs / test_connection yet.
    # "Google Gemini": {
    #     "models": ["gemini-2.0-flash", "gemini-1.5-pro"],
    #     "env": "GOOGLE_API_KEY",
    #     "custom_url": False,
    #     "hint": "AI...",
    # },
    # "Custom (OpenAI-compatible)": {
    #     "models": [],
    #     "env": "",
    #     "custom_url": True,
    #     "hint": "API key for your endpoint",
    # },
}

# RAGPipeline.query_mcq implements only windowed late chunking.
# RETRIEVAL_METHODS = ["Windowed late chunking", "Naive chunking", "BM25"]
RETRIEVAL_METHODS = ["Windowed late chunking"]
DIFFICULTIES = ["Mixed", "Easy", "Medium", "Hard"]

# ---------------------------------------------------------------- lazy singletons

_VS = None
_LC = None


def _get_vector_store():
    global _VS
    if _VS is None:
        import config
        from src.doc_processing.vector_store import VectorStore

        persist_dir = str(PROJECT_ROOT / "storage" / "chroma_db")
        config.PERSIST_DIR = persist_dir
        _VS = VectorStore(persist_dir=persist_dir)
    return _VS


def _get_late_chunking():
    global _LC
    if _LC is None:
        import config
        from src.doc_processing.late_chunking import LateChunking

        _LC = LateChunking(model_name=config.MODEL, tokenizer_name=config.TOKENIZER)
    return _LC


def _taxonomy_path(subject = None):
    # local_tax = PROJECT_ROOT / "Datasets" / "Jsons" / "datamining.json"
    # if local_tax.exists():
    #     return str(local_tax)
    # import config
    # return config.TAXONOMY_PATH
    import config
    return config.taxonomy_path_for(subject)


# Expose real subjects and filename-based inference to the GUI.
def list_subjects():
    import config
    return list(config.AVAILABLE_SUBJECTS)


def infer_subject(doc_path_or_name):
    import config
    return config.infer_subject(doc_path_or_name)


# ---------------------------------------------------------------- documents


def display_name(path, max_len = 30):
    stem = Path(path).stem.replace("_", " ").replace("-", " ").strip()
    return stem if len(stem) <= max_len else stem[: max_len - 1].rstrip() + "..."


def list_documents():
    vs = _get_vector_store()
    docs = []
    for col_info in vs.client.list_collections():
        col = vs.client.get_collection(name=col_info.name, embedding_function=None)
        meta = col.metadata or {}
        src_path = meta.get("source_path")
        if not src_path:
            continue
        # Do not list collections whose source PDF was deleted or moved.
        if not Path(str(src_path)).is_file():
            continue
        chunk_count = col.count()
        page_count = int(meta.get("page_count", 0))
        if not page_count and chunk_count > 0:
            try:
                sample = col.get(include=["metadatas"])
                max_p = max(
                    (m.get("page_end", 0) or 0) for m in (sample.get("metadatas") or [])
                )
                page_count = int(max_p)
            except Exception:
                page_count = 0
        # Carry the content-hash collection id into DocInfo.
        docs.append(
            DocInfo(
                path=str(src_path),
                name=display_name(src_path),
                pages=page_count,
                chunks=chunk_count,
                doc_id=col.name,
            )
        )
    return docs


def is_indexed(path):
    if not Path(path).exists():
        return False
    return _get_vector_store().is_indexed(str(path))


def get_document(path):
    # Match by exact path, then by content-hash id for aliases.
    # for d in list_documents():
    #     if os.path.normpath(d.path) == os.path.normpath(str(path)):
    #         return d
    # return None
    target = str(path)
    docs = list_documents()
    for d in docs:
        if os.path.normpath(d.path) == os.path.normpath(target):
            return d
    if Path(target).is_file():
        try:
            target_id = _get_vector_store().document_id(target)
        except OSError:
            return None
        for d in docs:
            if d.doc_id == target_id:
                return d
    return None


def relink_document(path):
    """Point an existing content-addressed index at this valid file path."""
    # Reopening the same bytes at a new path must update source_path.
    if not Path(path).is_file():
        return None
    vs = _get_vector_store()
    try:
        if not vs.is_indexed(str(path)):
            return None
    except OSError:
        return None
    vs.update_source_path(str(path))
    return get_document(path)


def index_document(path, force, progress):
    from src.doc_processing.ragpipeline import RAGPipeline
    from src.doc_processing.text_extraction import Extraction

    pdf_path = str(path)
    vs = _get_vector_store()

    # Original deleted the existing index before validating the new import.
    # if force:
    #     progress(5, "Clearing existing index")
    #     vs.delete(pdf_path)

    if vs.is_indexed(pdf_path) and not force:
        progress(100, "Already indexed")
        # Keep source_path aligned with the open alias path.
        # existing = get_document(pdf_path)
        vs.update_source_path(pdf_path)
        existing = get_document(pdf_path)
        if existing:
            return existing

    progress(10, "Extracting text from PDF")
    pages = Extraction(pdf_path).extract_text()
    total_pages = len(pages)

    progress(30, "Filtering noise pages")
    # Original removed every page under 30 words, leaving slide/short PDFs empty.
    # clean_pages = [(p, t) for p, t in pages if not RAGPipeline._is_noise_chunk(t)]
    clean_pages = [(p, t) for p, t in pages if isinstance(t, str) and t.strip()]
    if not clean_pages:
        raise ValueError(
            f"No extractable text found in '{Path(pdf_path).name}'. "
            "The PDF may be empty, image-only, or corrupted."
        )

    progress(45, "Loading embedding model & chunking")
    lc = _get_late_chunking()

    progress(65, "Generating windowed late-chunk embeddings")
    chunk_embeddings = lc.run(clean_pages)

    # Never send an empty document to Chroma's upsert.
    if not lc.chunks or not chunk_embeddings:
        raise ValueError(
            f"No chunks could be created from '{Path(pdf_path).name}'. "
            "The PDF may contain too little usable text."
        )

    # Replace the old index only after extraction/chunking/embedding succeeded.
    # Back up the existing index before deletion and restore it if the new store fails.
    backup = None
    if force:
        if vs.is_indexed(pdf_path):
            backup = vs.load_with_embeddings(pdf_path)
        progress(85, "Replacing existing index")
        vs.delete(pdf_path)

    progress(90, "Saving chunks to ChromaDB")
    # vs.store(pdf_path, lc.chunks, chunk_embeddings, lc.chunk_pages)
    try:
        vs.store(pdf_path, lc.chunks, chunk_embeddings, lc.chunk_pages)
    except Exception:
        vs.delete(pdf_path)
        if backup is not None and backup[0]:
            try:
                import torch
                backup_chunks, backup_pages, backup_embeddings = backup
                restore_embeddings = [torch.tensor(e) for e in backup_embeddings]
                vs.store(pdf_path, backup_chunks, restore_embeddings, backup_pages)
            except Exception as restore_exc:
                print(f"[Index] WARNING: failed to restore previous index: {restore_exc}")
        raise

    try:
        col = vs._get_or_create_collection(pdf_path)
        # Do not pass hnsw:space to modify(); Chroma rejects it.
        # col.modify(
        #     metadata={
        #         "source_path": pdf_path,
        #         "hnsw:space": "cosine",
        #         "page_count": total_pages,
        #     }
        # )
        col.modify(
            metadata={
                "source_path": pdf_path,
                "page_count": total_pages,
            }
        )
    except Exception:
        pass

    progress(100, "Done")
    return DocInfo(
        path=pdf_path,
        name=display_name(pdf_path),
        pages=total_pages,
        chunks=len(lc.chunks),
        # Return the content-hash collection id.
        doc_id=vs.document_id(pdf_path),
    )


# ---------------------------------------------------------------- generation


def _parse_page_range(source_pages):
    if not source_pages:
        return None, None
    nums = []
    for item in source_pages:
        cleaned = (
            str(item)
            .replace("Pages", "")
            .replace("Page", "")
            .replace("[", "")
            .replace("]", "")
        )
        for tok in cleaned.split("-"):
            tok = tok.strip()
            if tok.isdigit():
                nums.append(int(tok))
    if not nums:
        return None, None
    return min(nums), max(nums)


def generate_mcqs(doc, opts, llm, progress):
    import config
    from src.doc_processing.ragpipeline import RAGPipeline

    provider = (llm.provider or "").strip()
    if provider not in ("Groq",):
        raise ValueError(
            f"Provider '{provider}' is not implemented for generation yet. "
            "Select 'Groq' in Settings."
        )

    # api_key = llm.api_key or os.getenv("GROQ_API_KEY", "")
    api_key = llm.api_key or os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise ValueError(
            "No API key found. Open Settings (key icon) and choose Groq, or add GROQ_API_KEY to .env."
        )

    # if llm.model and llm.provider == "Groq":
    #     config.LLM_MODEL = llm.model
    if llm.model:
        config.LLM_MODEL = llm.model

    progress(15, "Loading retrieval model")
    lc = _get_late_chunking()
    vs = _get_vector_store()

    progress(30, "Initializing RAG pipeline")
    # Use the selected subject (or infer from the PDF) instead of defaulting to Data Mining.
    # rag = RAGPipeline(
    #     late_chunking=lc,
    #     api_key=api_key,
    #     vector_store=vs,
    #     taxonomy_path=_taxonomy_path(getattr(opts, "subject", None)),
    # )
    # Taxonomy disabled: skip subject inference and taxonomy path resolution.
    # subject = (getattr(opts, "subject", "") or "").strip()
    # if not subject:
    #     subject = infer_subject(doc.path) or infer_subject(doc.name)
    rag = RAGPipeline(
        late_chunking=lc,
        api_key=api_key,
        vector_store=vs,
        # taxonomy_path=_taxonomy_path(subject or None),
    )

    # Preserve the all-topics sentinel so query_mcq uses the full subject taxonomy.
    # query = opts.topic.strip() if opts.topic.strip() else "all_topics"
    # query = opts.topic.strip() if opts.topic.strip() else ""
    # retrieval_query = query or doc.name
    query = opts.topic.strip() if opts.topic.strip() else "all_topics"
    retrieval_query = query

    progress(50, f"Retrieving context & generating {opts.n} MCQs")

    # raw_response = rag.query_mcq(
    #     query=query,
    #     pdf_path=doc.path,
    #     num_questions=opts.n,
    #     save_json=False,
    # )
    result = rag.query_mcq(
        query=retrieval_query,
        pdf_path=doc.path,
        num_questions=opts.n,
        save_json=False,
        retrieval_method=opts.retrieval,
        n_options=opts.n_options,
        difficulty=opts.difficulty,
    )

    # if not raw_response:
    if result is None:
        raise RuntimeError(
            f"No relevant context found in '{doc.name}' for topic '{opts.topic.strip() or 'all topics'}'. "
            "Try leaving Focus topic empty or entering a keyword from the PDF."
        )

    # raw_response was a dict; re-parsing as text crashed here.
    # progress(85, "Parsing generated MCQs")
    # parsed = rag._parse_mcq_response(raw_response, query, doc.path)
    # raw_questions = parsed.get("questions", [])

    progress(85, "Collecting generated MCQs")
    raw_questions = result.get("questions", [])

    # old source-passage retrieval (superseded by per-question
    # source_chunk attached in RAGPipeline.query_mcq via cited pages)
    # retrieved = rag._retrieve(
    #     query if query != "all_topics" else doc.name,
    #     doc.path,
    #     top_k=max(5, opts.n),
    # )

    mcqs = []
    letters = ["A", "B", "C", "D"]
    for idx, q in enumerate(raw_questions):
        opts_dict = q.get("options") or {}
        # ordered_opts = [opts_dict[L] for L in letters if L in opts_dict and opts_dict[L]]
        present = [L for L in letters if opts_dict.get(L)]
        ordered_opts = [opts_dict[L] for L in present]
        if len(ordered_opts) < 2:
            continue

        # ans_letter = (q.get("correct_answer") or "A").strip().upper()
        # ans_idx = letters.index(ans_letter) if ans_letter in letters else 0
        # ans_idx = min(ans_idx, len(ordered_opts) - 1)
        ans_letter = (q.get("correct_answer") or "").strip().upper()
        if ans_letter not in present:
            continue
        ans_idx = present.index(ans_letter)

        diff = (q.get("difficulty") or "Medium").strip().capitalize()
        if diff not in ("Easy", "Medium", "Hard"):
            diff = "Medium"

        # silent relabel
        # if opts.difficulty != "Mixed" and diff != opts.difficulty:
        #     diff = opts.difficulty

        p_start, p_end = _parse_page_range(q.get("source_pages"))
        # old fallback to retrieved[idx % len(retrieved)]
        # chunk_text = ""
        # if retrieved:
        #     c_text, c_page, _ = retrieved[idx % len(retrieved)]
        #     chunk_text = c_text
        #     if p_start is None and isinstance(c_page, dict):
        #         p_start = c_page.get("page_start")
        #         p_end = c_page.get("page_end")

        mcqs.append(
            MCQ(
                question=q.get("question", "").strip(),
                options=ordered_opts,
                answer_index=ans_idx,
                explanation=q.get("explanation", "").strip(),
                difficulty=diff,
                page_start=p_start,
                page_end=p_end,
                source_chunk=q.get("source_chunk", ""),
                difficulty_mismatch=(
                    opts.difficulty != "Mixed" and diff != opts.difficulty
                ),
            )
        )

    if not mcqs:
        raise RuntimeError(
            "The model returned text, but no valid MCQs could be parsed. Try generating again."
        )

    progress(100, "Done")
    return mcqs


# ---------------------------------------------------------------- BYOK


def test_connection(provider, model, api_key, base_url, progress):
    progress(30, f"Connecting to {provider}")
    if not api_key:
        raise ValueError("No API key entered.")

    if provider == "Groq":
        from groq import Groq

        client = Groq(api_key=api_key)
        client.chat.completions.create(
            model=model or "openai/gpt-oss-120b",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
        )
        progress(100, "Connected")
        return f"Connected to Groq ({model})."

    if provider == "OpenAI" or provider.startswith("Custom"):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError(
                "The 'openai' package is not installed. Add openai to requirements.txt."
            ) from e
        # Original unchecked endpoint (commented, not deleted).
        # client = OpenAI(api_key=api_key, base_url=base_url or None)
        # Validate scheme/host before transmitting the API key.
        safe_base_url = validate_base_url(base_url, provider)
        client = OpenAI(api_key=api_key, base_url=safe_base_url or None)
        client.chat.completions.create(
            model=model or "gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
        )
        progress(100, "Connected")
        return f"Connected to {provider} ({model})."

    # raise ValueError(f"Select 'Groq' in Settings to use your GROQ_API_KEY.")
    raise ValueError(
        f"Provider '{provider}' is advertised in the UI but not implemented in "
        f"services.test_connection. Either implement it here or remove it from PROVIDERS."
    )


def format_pages(start, end):
    if start is None:
        return ""
    return f"Page {start}" if start == end or end is None else f"Pages {start}-{end}"