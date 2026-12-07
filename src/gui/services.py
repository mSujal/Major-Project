"""
Service layer: the ONLY module the GUI calls for anything backend-related.

Everything here is a stub that returns plausible fake data so the interface can be
run and reviewed on its own. Each function documents what the real implementation
should do. Set STUB_MODE = False once the real functions are wired in.
"""
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

STUB_MODE = True

# progress(percent: int, message: str) -> None. Raises InterruptedError if cancelled.
Progress = Callable[[int, str], None]

# ---------------------------------------------------------------- data models


@dataclass
class DocInfo:
    path: str
    name: str                 # display name shown in the sidebar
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
    flagged: bool = False     # teacher excluded it; never exported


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
    # models are suggestions only; the combo box is editable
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

# ---------------------------------------------------------------- documents

_REGISTRY: dict = {}


def display_name(path: str, max_len: int = 30) -> str:
    """
    How a document is named in the sidebar. Change this one function to change
    naming everywhere (e.g. strip a prefix, use PDF title metadata, etc.).
    """
    stem = Path(path).stem.replace("_", " ").replace("-", " ").strip()
    return stem if len(stem) <= max_len else stem[: max_len - 1].rstrip() + "..."


def list_documents() -> list:
    """
    TODO real: enumerate indexed PDFs. VectorStore keeps one Chroma collection per
    PDF (name 'pdf-<md5>') whose metadata holds 'source_path'. Iterate
    vs.client.list_collections(), read metadata['source_path'], and use
    col.count() for the chunk count.
    """
    return list(_REGISTRY.values())


def is_indexed(path: str) -> bool:
    """TODO real: VectorStore.is_indexed(path)."""
    return str(path) in _REGISTRY


def get_document(path: str) -> Optional[DocInfo]:
    return _REGISTRY.get(str(path))


def index_document(path: str, force: bool, progress: Progress) -> DocInfo:
    """
    TODO real: run the existing indexing pipeline, reporting progress per stage:
      Extraction(path).extract_text()            -> pages
      LateChunking._chunk / _tokenize_full /
      _find_token_boundaries / _embed_windowed   -> chunk embeddings
      VectorStore.store(...)
    If force: VectorStore.delete(path) first.
    Load the LateChunking model ONCE for the whole app, not per call.
    """
    stages = [
        (8, "Extracting text"),
        (30, "Splitting into chunks"),
        (45, "Tokenizing document"),
        (90, "Embedding chunks"),
        (100, "Saving to vector store"),
    ]
    for pct, msg in stages:
        progress(pct, msg)
        time.sleep(0.45)
    doc = DocInfo(path=str(path), name=display_name(path), pages=148, chunks=312)
    _REGISTRY[str(path)] = doc
    return doc


# ---------------------------------------------------------------- generation

_SAMPLE_OPTIONS = [
    "It restricts attention to a fixed local window",
    "It embeds the full text before splitting it into chunks",
    "It removes stop words before indexing",
    "It stores one vector per document page",
    "It replaces the tokenizer with a character model",
]


def generate_mcqs(doc: DocInfo, opts: GenOptions, llm: LLMConfig, progress: Progress) -> list:
    """
    TODO real: call the RAG pipeline (ragpipeline.py) to retrieve passages with
    opts.retrieval and ask the model in `llm` for opts.n questions. Return MCQ
    objects including page_start/page_end from the chunk metadata and the
    source_chunk text.
    """
    questions = []
    diffs = ["Easy", "Medium", "Hard"] if opts.difficulty == "Mixed" else [opts.difficulty]
    for i in range(opts.n):
        progress(int((i + 1) / opts.n * 100), f"Generating question {i + 1} of {opts.n}")
        time.sleep(0.12)
        opts_list = _SAMPLE_OPTIONS[: opts.n_options]
        start = 3 + i * 4
        questions.append(MCQ(
            question=f"[Sample {i + 1}] Which statement best describes the approach used in section {i + 2} of the document?",
            options=list(opts_list),
            answer_index=1 % len(opts_list),
            explanation="Placeholder explanation. The generator should justify the answer using the retrieved passage.",
            difficulty=diffs[i % len(diffs)],
            page_start=start,
            page_end=start + (1 if i % 3 == 0 else 0),
            source_chunk="Placeholder source passage. The real pipeline should put the retrieved chunk text here so the "
                         "reader can verify the answer against the document.",
        ))
    return questions


# ---------------------------------------------------------------- BYOK

def test_connection(provider: str, model: str, api_key: str, base_url: str, progress: Progress) -> str:
    """
    TODO real: make the cheapest possible request (e.g. 1-token completion) to the
    provider with these credentials. Return a short success message, or raise an
    Exception whose message explains the failure (auth, model name, network).
    """
    progress(50, "Contacting provider")
    time.sleep(0.6)
    if not api_key:
        raise ValueError("No API key entered.")
    return f"Connected to {provider} ({model}). [stub]"


def format_pages(start, end) -> str:
    """Same output as LateChunking.format_page_citation, without importing torch."""
    if start is None:
        return ""
    return f"Page {start}" if start == end or end is None else f"Pages {start}-{end}"
