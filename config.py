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

TAXONOMY_PATH = str(_PROJECT_ROOT / "Datasets" / "Jsons" / "datamining.json")