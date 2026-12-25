"""
Service layer: the ONLY module the GUI calls for anything backend-related.
Wired to Extraction, LateChunking, VectorStore, and RAGPipeline.
"""
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

STUB_MODE = False

Progress = Callable[[int, str], None]

# ---------------------------------------------------------------- data models


@dataclass
class DocInfo:
    path: str
    name: str
    pages: int = 0
    chunks: int = 0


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


@dataclass
class GenOptions:
    n: int = 10
    difficulty: str = "Mixed"
    retrieval: str = "Windowed late chunking"
    topic: str = ""
    n_options: int = 4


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
    "Anthropic": {
        "models": ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"],
        "env": "ANTHROPIC_API_KEY",
        "custom_url": False,
        "hint": "sk-ant-...",
    },
    "OpenAI": {
        "models": ["gpt-4o", "gpt-4o-mini"],
        "env": "OPENAI_API_KEY",
        "custom_url": False,
        "hint": "sk-...",
    },
    "Google Gemini": {
        "models": ["gemini-2.0-flash", "gemini-1.5-pro"],
        "env": "GOOGLE_API_KEY",
        "custom_url": False,
        "hint": "AI...",
    },
    "Custom (OpenAI-compatible)": {
        "models": [],
        "env": "",
        "custom_url": True,
        "hint": "API key for your endpoint",
    },
}

RETRIEVAL_METHODS = ["Windowed late chunking", "Naive chunking", "BM25"]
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


def _taxonomy_path() -> str:
    local_tax = PROJECT_ROOT / "Datasets" / "Jsons" / "datamining.json"
    if local_tax.exists():
        return str(local_tax)
    import config
    return config.TAXONOMY_PATH


# ---------------------------------------------------------------- documents


def display_name(path: str, max_len: int = 30) -> str:
    stem = Path(path).stem.replace("_", " ").replace("-", " ").strip()
    return stem if len(stem) <= max_len else stem[: max_len - 1].rstrip() + "..."


def list_documents() -> list:
    vs = _get_vector_store()
    docs = []
    for col_info in vs.client.list_collections():
        col = vs.client.get_collection(name=col_info.name, embedding_function=None)
        meta = col.metadata or {}
        src_path = meta.get("source_path")
        if not src_path:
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
        docs.append(
            DocInfo(
                path=str(src_path),
                name=display_name(src_path),
                pages=page_count,
                chunks=chunk_count,
            )
        )
    return docs


def is_indexed(path: str) -> bool:
    if not Path(path).exists():
        return False
    return _get_vector_store().is_indexed(str(path))


def get_document(path: str) -> Optional[DocInfo]:
    for d in list_documents():
        if os.path.normpath(d.path) == os.path.normpath(str(path)):
            return d
    return None


def index_document(path: str, force: bool, progress: Progress) -> DocInfo:
    from src.doc_processing.ragpipeline import RAGPipeline
    from src.doc_processing.text_extraction import Extraction

    pdf_path = str(path)
    vs = _get_vector_store()

    if force:
        progress(5, "Clearing existing index")
        vs.delete(pdf_path)

    if vs.is_indexed(pdf_path) and not force:
        progress(100, "Already indexed")
        existing = get_document(pdf_path)
        if existing:
            return existing

    progress(10, "Extracting text from PDF")
    pages = Extraction(pdf_path).extract_text()
    total_pages = len(pages)

    progress(30, "Filtering noise pages")
    clean_pages = [(p, t) for p, t in pages if not RAGPipeline._is_noise_chunk(t)]

    progress(45, "Loading embedding model & chunking")
    lc = _get_late_chunking()

    progress(65, "Generating windowed late-chunk embeddings")
    chunk_embeddings = lc.run(clean_pages)

    progress(90, "Saving chunks to ChromaDB")
    vs.store(pdf_path, lc.chunks, chunk_embeddings, lc.chunk_pages)

    try:
        col = vs._get_or_create_collection(pdf_path)
        col.modify(
            metadata={
                "source_path": pdf_path,
                "hnsw:space": "cosine",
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
    )


# ---------------------------------------------------------------- generation


def _parse_page_range(source_pages) -> tuple[Optional[int], Optional[int]]:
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


def generate_mcqs(doc: DocInfo, opts: GenOptions, llm: LLMConfig, progress: Progress) -> list:
    import config
    from src.doc_processing.ragpipeline import RAGPipeline

    api_key = llm.api_key or os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise ValueError(
            "No API key found. Open Settings (key icon) and choose Groq, or add GROQ_API_KEY to .env."
        )

    if llm.model and llm.provider == "Groq":
        config.LLM_MODEL = llm.model

    progress(15, "Loading retrieval model")
    lc = _get_late_chunking()
    vs = _get_vector_store()

    progress(30, "Initializing RAG pipeline")
    rag = RAGPipeline(
        late_chunking=lc,
        api_key=api_key,
        vector_store=vs,
        taxonomy_path=_taxonomy_path(),
    )

    query = opts.topic.strip() if opts.topic.strip() else "all_topics"
    progress(50, f"Retrieving context & generating {opts.n} MCQs")

    raw_response = rag.query_mcq(
        query=query,
        pdf_path=doc.path,
        num_questions=opts.n,
        save_json=False,
    )

    if not raw_response:
        raise RuntimeError(
            f"No relevant context found in '{doc.name}' for topic '{query}'. "
            "Try leaving Focus topic empty or entering a keyword from the PDF."
        )

    progress(85, "Parsing generated MCQs")
    parsed = rag._parse_mcq_response(raw_response, query, doc.path)
    raw_questions = parsed.get("questions", [])

    retrieved = rag._retrieve(
        query if query != "all_topics" else doc.name,
        doc.path,
        top_k=max(5, opts.n),
    )

    mcqs: list[MCQ] = []
    letters = ["A", "B", "C", "D", "E"]
    for idx, q in enumerate(raw_questions):
        opts_dict = q.get("options") or {}
        ordered_opts = [opts_dict[L] for L in letters if L in opts_dict and opts_dict[L]]
        if len(ordered_opts) < 2:
            continue

        ans_letter = (q.get("correct_answer") or "A").strip().upper()
        ans_idx = letters.index(ans_letter) if ans_letter in letters else 0
        ans_idx = min(ans_idx, len(ordered_opts) - 1)

        diff = (q.get("difficulty") or "Medium").strip().capitalize()
        if diff not in ("Easy", "Medium", "Hard"):
            diff = "Medium"
        if opts.difficulty != "Mixed" and diff != opts.difficulty:
            diff = opts.difficulty

        p_start, p_end = _parse_page_range(q.get("source_pages"))
        chunk_text = ""
        if retrieved:
            c_text, c_page, _ = retrieved[idx % len(retrieved)]
            chunk_text = c_text
            if p_start is None and isinstance(c_page, dict):
                p_start = c_page.get("page_start")
                p_end = c_page.get("page_end")

        mcqs.append(
            MCQ(
                question=q.get("question", "").strip(),
                options=ordered_opts,
                answer_index=ans_idx,
                explanation=q.get("explanation", "").strip(),
                difficulty=diff,
                page_start=p_start,
                page_end=p_end,
                source_chunk=chunk_text,
            )
        )

    if not mcqs:
        raise RuntimeError(
            "The model returned text, but no valid MCQs could be parsed. Try generating again."
        )

    progress(100, "Done")
    return mcqs


# ---------------------------------------------------------------- BYOK


def test_connection(provider: str, model: str, api_key: str, base_url: str, progress: Progress) -> str:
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
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=base_url or None)
        client.chat.completions.create(
            model=model or "gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
        )
        progress(100, "Connected")
        return f"Connected to {provider} ({model})."

    raise ValueError(f"Select 'Groq' in Settings to use your GROQ_API_KEY.")


def format_pages(start, end) -> str:
    if start is None:
        return ""
    return f"Page {start}" if start == end or end is None else f"Pages {start}-{end}"