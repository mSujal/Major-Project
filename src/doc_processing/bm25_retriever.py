import re  
import string
from pathlib import Path 
from rank_bm25 import BM25Okapi

# NEW IMPORTS for stopwords and stemming
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Avoid NLTK download / corpus loading at import time.
# # Download the data quietly if it's not already there
# try:
#     nltk.data.find('corpora/stopwords')
# except LookupError:
#     nltk.download('stopwords', quiet=True)
#
# _stemmer = PorterStemmer()
# _stop_words = set(stopwords.words('english'))
_stemmer = None
_stop_words = set()
_nltk_ready = False


def _ensure_nltk_ready():
    """Download/load NLTK stopwords on first tokenization."""
    global _stemmer, _stop_words, _nltk_ready
    if _nltk_ready:
        return
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    _stemmer = PorterStemmer()
    _stop_words = set(stopwords.words('english'))
    _nltk_ready = True


def _tokenize(text):
    _ensure_nltk_ready()
    text = text.lower()
    # Replace punctuation with spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    
    # NEW: Remove stopwords and apply stemming
    tokens = [
        _stemmer.stem(t) for t in tokens 
        if t not in _stop_words and len(t) > 1
    ]
    return tokens


class BM25Retriever:
    def __init__(self, chunks, chunk_pages):
        if len(chunks) != len(chunk_pages):
            raise ValueError(
                f"chunks ({len(chunks)}) and chunk_pages ({len(chunk_pages)}) "
                "length mismatch -- was matched list passed from same vector_store.load() call"
            )

        self.chunks = chunks
        self.chunk_pages = chunk_pages
        self._tokenized_corpus = [_tokenize(c) for c in chunks]
        self.bm25 = BM25Okapi(self._tokenized_corpus)

    def retrieve(self, query, top_k=5):
        tokenized_query = _tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[
            :top_k
        ]

        return [
            (self.chunks[i], self.chunk_pages[i], round(float(scores[i]), 4))
            for i in ranked
        ]


def build_bm25_for_pdf(vector_store, pdf_path):
    if not vector_store.is_indexed(pdf_path):
        raise ValueError(
            f"'{pdf_path}' is not indexed in this VectorStore."
            "Run indexing script against store first -- BM25 needs chunk text even though it ekips embedding"
        )

    chunks, pages = vector_store.load(pdf_path)
    return BM25Retriever(chunks, pages)
