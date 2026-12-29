import torch
from pathlib import Path

#########################################
#           PARAMETERS                  #
#########################################
TOP_K = 5
MCQ_TOP_K = 10
MCQ_RELEVANCE_THRESHOLD = 0.8
QNA_RELEVANCE_THRESHOLD = 0.8

MODEL = "nomic-ai/nomic-embed-text-v1.5"
TOKENIZER = "nomic-ai/nomic-embed-text-v1.5"

MODEL_REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"
TOKENIZER_REVISION = MODEL_REVISION
ALLOW_REMOTE_MODEL_CODE = False

MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_PDF_PAGES = 1000
MAX_CORPUS_CHARS = 5_000_000
MAX_EXTRACTION_SECONDS = 600
MAX_EMBEDDING_SECONDS = 1800

# Automatically use CUDA if available, else CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

_PROJECT_ROOT = Path(__file__).resolve().parent
PERSIST_DIR = str(_PROJECT_ROOT / "storage" / "chroma_db")

LLM_MODEL = "openai/gpt-oss-120b"
LOCAL_MODEL = None

#########################################
#           PARAMETERS                  #
#########################################
SHUFFLE_SEED = 2026

#########################################
#           STATE MANAGEMENT            #
#########################################
CURRENT_PDF = None

# TAXONOMY_PATH = str(_PROJECT_ROOT / "Datasets" / "Jsons" / "datamining.json")

TAXONOMY_DIR = _PROJECT_ROOT / "data" / "Jsons"

SUBJECT_TAXONOMIES = {
    "datamining": "datamining.json",
    "data mining": "datamining.json",
    "data_mining": "datamining.json",
    "software engineering": "software_engineering.json",
    "software_engineering": "software_engineering.json",
    "computer network": "computer_network.json",
    "computer networks": "computer_network.json",
    "computer_network": "computer_network.json",
    "artificial intelligence": "artificial_intelligence.json",
    "artificial_intelligence": "artificial_intelligence.json",
    "physics": "physics.json",
    "engineering physics": "physics.json",
    "microprocessor": "microprocessor.json",
    "embedded systems": "embededsystem.json",
    "embedded system": "embededsystem.json",
    "embededsystem": "embededsystem.json",
    "project management": "project_management.json",
    "project_management": "project_management.json",
}

DEFAULT_SUBJECT = "datamining"

SUBJECT_FILES = {
    "Data Mining": "datamining.json",
    "Software Engineering": "software_engineering.json",
    "Computer Network": "computer_network.json",
    "Artificial Intelligence": "artificial_intelligence.json",
    "Engineering Physics": "physics.json",
    "Microprocessor": "microprocessor.json",
    "Embedded System": "embededsystem.json",
    "Project Management": "project_management.json",
}
AVAILABLE_SUBJECTS = list(SUBJECT_FILES)


def infer_subject(text):
    """Best-effort subject lookup from a PDF path/name; empty string if unknown."""
    import re

    if not text:
        return ""
    normalized = re.sub(r"[^a-z0-9]+", "", Path(str(text)).stem.lower())
    if not normalized:
        return ""
    matches = []
    for label, filename in SUBJECT_FILES.items():
        for candidate in (label, Path(filename).stem):
            candidate_norm = re.sub(r"[^a-z0-9]+", "", candidate.lower())
            if candidate_norm and (
                candidate_norm in normalized or normalized in candidate_norm
            ):
                matches.append((len(candidate_norm), label))
    return max(matches)[1] if matches else ""


def taxonomy_path_for(subject = None):
    key_raw = (subject or DEFAULT_SUBJECT).strip().lower()
    key = key_raw.replace(" ", "_")
    fname = SUBJECT_TAXONOMIES.get(key_raw) or SUBJECT_TAXONOMIES.get(key)
    if fname is None:
        # candidate = TAXONOMY_DIR / f"{key}.json"
        # if candidate.exists():
        #     return str(candidate)
        # fname = SUBJECT_TAXONOMIES[DEFAULT_SUBJECT]
        taxonomy_root = TAXONOMY_DIR.resolve()
        safe_key = bool(key) and all(ch.isalnum() or ch in "_-" for ch in key)
        candidate = (TAXONOMY_DIR / f"{key}.json").resolve() if safe_key else None
        if candidate is not None:
            try:
                candidate.relative_to(taxonomy_root)
            except ValueError:
                candidate = None
        if candidate is not None and candidate.exists():
            return str(candidate)
        fname = SUBJECT_TAXONOMIES[DEFAULT_SUBJECT]
    path = (TAXONOMY_DIR / fname).resolve()
    try:
        path.relative_to(TAXONOMY_DIR.resolve())
    except ValueError as exc:
        raise ValueError(f"Invalid taxonomy path: {path}") from exc
    if not path.exists():
        raise FileNotFoundError(f"Taxonomy file not found: {path}")
    return str(path)


# Backwards-compatible constant
TAXONOMY_PATH = str(TAXONOMY_DIR / "datamining.json")