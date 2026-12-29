"""
Late chunking Implementation
"""

import bisect
import os
# Timing guard for embedding work.
import time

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
        window_size=None,
        window_overlap=None,
    ):
        # Original unpinned remote-code loading (commented, not deleted).
        # self.tokenizer = AutoTokenizer.from_pretrained(
        #     tokenizer_name, trust_remote_code=True
        # )
        # self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
        # Load immutable, pinned revisions and never execute remote repository code.
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            revision=getattr(config, "TOKENIZER_REVISION", None),
            trust_remote_code=getattr(config, "ALLOW_REMOTE_MODEL_CODE", False),
        )
        self.model = AutoModel.from_pretrained(
            model_name,
            revision=getattr(config, "MODEL_REVISION", None),
            trust_remote_code=getattr(config, "ALLOW_REMOTE_MODEL_CODE", False),
        )

        self.device = config.DEVICE
        self.model = self.model.to(self.device)
        self.model.eval()
        torch.set_num_threads(
            getattr(config, "TORCH_THREADS", None) or max(1, (os.cpu_count() or 2) // 2)
        )

        # Monkey-patch: NomicBertModel doesn't have get_extended_attention_mask in transformers >= 4.30
        # This method is from the base PreTrainedModel/BertPreTrainedModel in older versions
        if not hasattr(self.model, 'get_extended_attention_mask'):
            def get_extended_attention_mask(model_self, attention_mask, input_shape, device=None):
                if device is None:
                    device = attention_mask.device
                # attention_mask is a tensor of shape [batch_size, seq_length]
                # We can provide a self-attention mask of dimensions [batch_size, 1, 1, seq_length]
                extended_attention_mask = attention_mask[:, None, None, :]
                extended_attention_mask = extended_attention_mask.to(dtype=next(model_self.parameters()).dtype)
                extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(extended_attention_mask.dtype).min
                return extended_attention_mask
            self.model.get_extended_attention_mask = get_extended_attention_mask.__get__(self.model, type(self.model))

        self.splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            self.tokenizer,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False,
            add_start_index=False,
        )

        on_cuda = str(self.device).startswith("cuda")
        self.window_size = window_size or getattr(config, "WINDOW_SIZE", None) or (8192 if on_cuda else 2048)
        self.window_overlap = window_overlap or getattr(config, "WINDOW_OVERLAP", None) or (1024 if on_cuda else 512)
        if not chunk_size <= self.window_overlap < self.window_size:
            raise ValueError("Require chunk_size <= window_overlap < window_size")
        self.window_stride = self.window_size - self.window_overlap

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
        docs = self.splitter.create_documents([full_corpus])

        prev_start = -1
        skipped = 0
        for doc in docs:
            stripped = doc.page_content.strip()
            if not stripped:
                continue

            char_start = full_corpus.find(stripped, prev_start + 1)
            if char_start == -1:
                skipped += 1
                print(f"[LateChunking] WARNING: could not locate chunk in corpus, skipping "
                      f"(first 60 chars: {stripped[:60]!r})")
                continue

            char_end = char_start + len(stripped)
            prev_start = char_start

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

        if skipped > 0:
            print(f"[LateChunking] WARNING: skipped {skipped} chunk(s) not found in corpus")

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
        """Map each chunk's char span to (tok_start, tok_end) inclusive, as indices into input_ids."""
        offsets = offset_mapping[0].tolist() if offset_mapping.dim() == 3 else offset_mapping.tolist()
        prefix_chars = len("search_document: ")

        # Keep only real corpus tokens: drop special tokens (end <= start) and prefix tokens.
        tok_idx, char_starts, char_ends = [], [], []
        for i, (s, e) in enumerate(offsets):
            if e <= s or e <= prefix_chars:
                continue
            tok_idx.append(i)
            char_starts.append(max(0, s - prefix_chars))
            char_ends.append(e - prefix_chars)

        n = len(tok_idx)
        token_boundaries = []
        for idx, (cs, ce) in enumerate(self.chunk_offsets):
            a = bisect.bisect_right(char_ends, cs)         # first token ending after chunk start
            b = bisect.bisect_left(char_starts, ce) - 1    # last token starting before chunk end
            a = min(a, n - 1)
            b = min(max(b, a), n - 1)

            if corpus[cs:ce] != self.chunks[idx]:
                print(f"[LateChunking] WARNING: char-span mismatch for chunk {idx}")

            token_boundaries.append((tok_idx[a], tok_idx[b]))   # NO + prefix_len
        return token_boundaries

    def _window_starts(self, T):
        """Single source of truth for window start positions."""
        starts = list(range(0, max(T - self.window_size + 1, 1), self.window_stride))
        if starts and starts[-1] + self.window_size < T:
            starts.append(max(0, T - self.window_size))
        return starts

    def _embed_windowed(self, input_ids, token_boundaries):
        """Embed full token sequence in sliding windows, mean-pool per chunk."""
        input_ids = input_ids.to(self.device)
        T = input_ids.shape[1]
        chunk_embeddings = [None] * len(token_boundaries)
        chunk_best_coverage = [0] * len(token_boundaries)

        starts = self._window_starts(T)

        # Bound embedding time for oversized/untrusted documents.
        budget = getattr(config, "MAX_EMBEDDING_SECONDS", 1800)
        t_start = time.monotonic()
        deadline = t_start + budget
        print(f"[LateChunking] device={self.device}, threads={torch.get_num_threads()}", flush=True)

        for n, win_start in enumerate(starts, 1):
            # Stop if processing exceeds the configured budget.
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"Embedding exceeded {budget}s after {n - 1}/{len(starts)} windows. "
                    "Raise MAX_EMBEDDING_SECONDS or use a GPU."
                )
            win_end = min(win_start + self.window_size, T)
            win_ids = input_ids[:, win_start:win_end]
            win_mask = torch.ones_like(win_ids)

            print(f"[LateChunking] window {n}/{len(starts)} started", flush=True)
            with torch.inference_mode():
                outputs = self.model(input_ids=win_ids, attention_mask=win_mask)
                win_token_embs = outputs.last_hidden_state[0]

                for ci, (tok_start, tok_end) in enumerate(token_boundaries):
                    if tok_end < win_start or tok_start >= win_end:
                        continue
                    local_start = max(tok_start, win_start) - win_start
                    local_end = min(tok_end, win_end - 1) - win_start
                    coverage = local_end - local_start + 1
                    if coverage > chunk_best_coverage[ci]:
                        chunk_embeddings[ci] = (
                            win_token_embs[local_start : local_end + 1].mean(dim=0).float().cpu()
                        )
                        chunk_best_coverage[ci] = coverage

            del outputs, win_token_embs
            elapsed = time.monotonic() - t_start
            eta = elapsed / n * (len(starts) - n)
            print(f"[LateChunking] window {n}/{len(starts)} done, elapsed {elapsed:.0f}s, ETA {eta:.0f}s", flush=True)

        hidden = self.model.config.hidden_size
        for ci in range(len(chunk_embeddings)):
            if chunk_embeddings[ci] is None:
                print(
                    f"[LateChunking] WARNING: chunk {ci} has no embedding — using zeros"
                )
                chunk_embeddings[ci] = torch.zeros(hidden, device="cpu")

        return chunk_embeddings

    def _verify_boundaries(self, input_ids, token_boundaries, sample=20):
        import re, random
        norm = lambda s: re.sub(r"\s+", "", s.lower())
        idxs = random.sample(range(len(token_boundaries)), min(sample, len(token_boundaries)))
        bad = 0
        for ci in idxs:
            a, b = token_boundaries[ci]
            decoded = self.tokenizer.decode(input_ids[0, a:b + 1].tolist(), skip_special_tokens=True)
            if norm(decoded)[:20] != norm(self.chunks[ci])[:20]:
                bad += 1
        print(f"[LateChunking] boundary check: {len(idxs) - bad}/{len(idxs)} sampled chunks OK")

    def run(self, pages):
        """Full pipeline: chunk -> tokenize -> embed windowed -> pool per chunk."""
        # Reject empty/sparse page input with a clear error instead of empty upsert.
        pages = [
            (page_num, text)
            for page_num, text in (pages or [])
            if isinstance(text, str) and text.strip()
        ]
        if not pages:
            raise ValueError("No extractable text pages to chunk.")
        corpus = "\n\n".join(text for _, text in pages)

        # Reject unexpectedly large extracted corpora.
        max_chars = getattr(config, "MAX_CORPUS_CHARS", 5_000_000)
        if len(corpus) > max_chars:
            raise ValueError(
                f"Extracted document is too large ({len(corpus)} chars; limit {max_chars})."
            )

        self._chunk(pages)
        # Stop before tokenizing/embedding when chunking produced nothing.
        if not self.chunks:
            raise ValueError("No chunks were produced from the extracted document.")
        print(f"[LateChunking] {len(self.chunks)} chunks from {len(pages)} pages")

        input_ids, offset_mapping = self._tokenize_full(corpus)
        T = input_ids.shape[1]
        n_windows = len(self._window_starts(T))
        print(
            f"[LateChunking] {T} tokens -> {n_windows} window(s) "
            f"(size={self.window_size}, overlap={self.window_overlap})"
        )

        token_boundaries = self._find_token_boundaries(corpus, offset_mapping)
        self._verify_boundaries(input_ids, token_boundaries)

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
