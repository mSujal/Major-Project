"""
Late chunking Implementation
"""

import bisect
import os

import torch
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoModel, AutoTokenizer

import config


class LateChunking:
    def __init__(
        self,
        model_name,
        tokenizer_name,
        chunk_size=512,    
        chunk_overlap=100,   
        window_size=8192,
        window_overlap=1024,
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name, trust_remote_code=True
        )
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)

        self.device = config.DEVICE
        self.model = self.model.to(self.device)
        self.model.eval()
        torch.set_num_threads(os.cpu_count())

        self.splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            self.tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
        )

        self.window_size = window_size
        self.window_overlap = window_overlap
        self.window_stride = window_size - window_overlap

        self.chunks = []
        self.chunk_pages = []
        self.chunk_offsets = []  # (char_start, char_end) in corpus, not tokens
        self.chunk_embeddings = []

    def _chunk(self, pages):
        """Split pages into chunks across page boundaries, tracking exact char offsets."""
        self.chunks = []
        self.chunk_pages = []
        self.chunk_offsets = []

        # Build the full corpus and track where each page starts/ends
        corpus_parts = []
        page_char_ranges = []
        cursor = 0
        for page_num, text in pages:
            if corpus_parts:
                corpus_parts.append("\n\n")
                cursor += 2
            corpus_parts.append(text)
            page_char_ranges.append((page_num, cursor, cursor + len(text)))
            cursor += len(text)
        
        full_corpus = "".join(corpus_parts)

        # Split the ENTIRE corpus at once (allows chunks to cross page boundaries)
        docs = self.splitter.create_documents([full_corpus], add_start_index=True)

        for doc in docs:
            text = doc.page_content
            if not text.strip():
                continue

            local_start = doc.metadata.get("start_index")
            if local_start is None:
                continue

            stripped = text.strip()
            leading_ws = len(text) - len(text.lstrip())
            char_start = local_start + leading_ws
            char_end = char_start + len(stripped)

            # Map this chunk's char range to the pages it overlaps
            page_start = None
            page_end = None
            for p_num, p_start, p_end in page_char_ranges:
                # If chunk overlaps this page
                if char_start < p_end and char_end > p_start:
                    if page_start is None:
                        page_start = p_num
                    page_end = p_num

            if page_start is None:
                continue # Should not happen

            self.chunks.append(stripped)
            self.chunk_pages.append({"page_start": page_start, "page_end": page_end})
            self.chunk_offsets.append((char_start, char_end))

        assert len(self.chunks) == len(self.chunk_pages) == len(self.chunk_offsets), (
            f"chunk list length mismatch: chunks={len(self.chunks)}, "
            f"pages={len(self.chunk_pages)}, offsets={len(self.chunk_offsets)}"
        )
        print(f"[LateChunking] {len(self.chunks)} chunks for {len(pages)} pages")

    def _tokenize_full(self, corpus):
        """Tokenize the full corpus (with retrieval prefix) in one pass, no truncation."""
        prefixed = "search_document: " + corpus
        encoded = self.tokenizer(
            prefixed,
            return_tensors="pt",
            return_offsets_mapping=True,
            truncation=False,
            add_special_tokens=True,
        )
        return encoded["input_ids"], encoded["offset_mapping"]

    def _find_token_boundaries(self, corpus, offset_mapping):
        """Convert chunk char offsets to token offsets using offset_mapping."""
        offsets = offset_mapping[0].tolist() if offset_mapping.dim() == 3 else offset_mapping.tolist()
    
        # offset_mapping is relative to the PREFIXED string; shift into corpus coords.
        prefix_text = "search_document: "
        prefix_chars = len(prefix_text)
        char_starts = [max(0, o[0] - prefix_chars) for o in offsets]
        char_ends   = [max(0, o[1] - prefix_chars) for o in offsets]
    
        prefix_ids = self.tokenizer.encode(prefix_text, add_special_tokens=True)
        prefix_len = len(prefix_ids)
    
        token_boundaries = []
        n_tokens = len(offsets)
        for idx, (chunk_char_start, chunk_char_end) in enumerate(self.chunk_offsets):
            tok_start = bisect.bisect_right(char_ends, chunk_char_start)
            tok_end = bisect.bisect_left(char_starts, chunk_char_end) - 1
    
            if tok_start >= n_tokens:
                tok_start = n_tokens - 1
            if tok_end < tok_start:
                tok_end = tok_start
    
            if corpus[chunk_char_start:chunk_char_end].strip() != self.chunks[idx].strip():
                print(f"[LateChunking] WARNING: char-span mismatch for chunk {idx}")
    
            token_boundaries.append((tok_start + prefix_len, tok_end + prefix_len))
    
        return token_boundaries

    def _window_starts(self, T):
        """Single source of truth for window start positions."""
        starts = list(range(0, max(T - self.window_size + 1, 1), self.window_stride))
        if starts and starts[-1] + self.window_size < T:
            starts.append(max(0, T - self.window_size))
        return starts

    def _embed_windowed(self, input_ids, token_boundaries):
        """Embed full token sequence in sliding windows, mean-pool per chunk."""
        T = input_ids.shape[1]
        chunk_embeddings = [None] * len(token_boundaries)
        chunk_best_coverage = [0] * len(token_boundaries)

        starts = self._window_starts(T)

        for win_start in starts:
            win_end = min(win_start + self.window_size, T)
            win_ids = input_ids[:, win_start:win_end]
            win_mask = torch.ones_like(win_ids)

            with torch.inference_mode():
                outputs = self.model(
                    input_ids=win_ids,
                    attention_mask=win_mask,
                )
            win_token_embs = outputs.last_hidden_state[0]

            for ci, (tok_start, tok_end) in enumerate(token_boundaries):
                if tok_end < win_start or tok_start >= win_end:
                    continue

                local_start = max(tok_start, win_start) - win_start
                local_end = min(tok_end, win_end) - win_start

                if local_start > local_end:
                    continue

                coverage = local_end - local_start + 1
                if coverage > chunk_best_coverage[ci]:
                    chunk_emb = win_token_embs[local_start : local_end + 1].mean(dim=0)
                    chunk_embeddings[ci] = chunk_emb
                    chunk_best_coverage[ci] = coverage

        hidden = self.model.config.hidden_size
        for ci in range(len(chunk_embeddings)):
            if chunk_embeddings[ci] is None:
                print(
                    f"[LateChunking] WARNING: chunk {ci} has no embedding — using zeros"
                )
                chunk_embeddings[ci] = torch.zeros(hidden, device=self.device)

        return chunk_embeddings

    def run(self, pages):
        """Full pipeline: chunk -> tokenize -> embed windowed -> pool per chunk."""
        corpus = "\n\n".join(text for _, text in pages)

        self._chunk(pages)
        print(f"[LateChunking] {len(self.chunks)} chunks from {len(pages)} pages")

        input_ids, offset_mapping = self._tokenize_full(corpus)
        T = input_ids.shape[1]
        n_windows = len(self._window_starts(T))
        print(
            f"[LateChunking] {T} tokens -> {n_windows} window(s) "
            f"(size={self.window_size}, overlap={self.window_overlap})"
        )

        token_boundaries = self._find_token_boundaries(corpus, offset_mapping)

        input_ids = input_ids.to(self.device)
        self.chunk_embeddings = self._embed_windowed(input_ids, token_boundaries)

        print(f"[LateChunking] embedded {len(self.chunk_embeddings)} chunks")
        return self.chunk_embeddings

    @staticmethod
    def format_page_citation(page_info):
        """Format a page reference for display."""
        if isinstance(page_info, dict):
            start = page_info["page_start"]
            end = page_info["page_end"]
        elif isinstance(page_info, tuple):
            start, end = page_info
        else:
            return f"Page: {page_info}"

        if start == end:
            return f"Page: {start}"
        return f"Pages: {start}-{end}"
