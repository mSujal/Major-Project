"""
    Extract the text from the PDF file.

    Two ways the text is extracted from PDF:
        1. Plain text extracted usinf PyMuPDF4LLM in text form.
        2. OCR using pytesseract if text is not extractable.
"""

# Imports for document size/time bounds.
import os
import time

import pymupdf4llm 
import pytesseract 
import fitz
from pdf2image import convert_from_path

# Central resource-limit configuration.
import config

class Extraction:
    def __init__(self, pdf_path):
        """
        Args:
            pdf_path: pdf from which the text is to be extracted
        """
        self.pdf_path = pdf_path 

    def _ocr_page(self, page_num, deadline = None):  # accept extraction deadline
        """
        Fallback OCR for single page that is not extractable

        Args:
            page_num: Single page in which OCR is to be applied
        """
        # Bound OCR subprocesses by remaining extraction time.
        # images = convert_from_path(self.pdf_path, first_page=page_num, last_page=page_num, dpi=300)
        ocr_timeout = getattr(config, "OCR_TIMEOUT_SECONDS", 120)
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("PDF extraction timed out during OCR.")
            ocr_timeout = max(1, min(ocr_timeout, int(remaining)))
        images = convert_from_path(
            self.pdf_path, first_page=page_num, last_page=page_num,
            dpi=300, timeout=ocr_timeout,
        )
        if not images:
            return "" # Nothing can be done for the page
        # return pytesseract.image_to_string(images[0]).strip()   # <-- added parentheses
        return pytesseract.image_to_string(images[0], timeout=ocr_timeout).strip()

    def extract_text(self):
        """
        Return list of (page_num, clean_text) tuples, one per page chunk
        """
        # Original unbounded extraction (commented, not deleted).
        # page_chunks = pymupdf4llm.to_text(self.pdf_path, page_chunks=True, show_progress=True)
        #
        # # pymupdf4llm does not expose per-page images in this version, so inspect
        # # the source document directly to distinguish scanned pages from blanks.
        # doc = fitz.open(self.pdf_path)
        # Enforce file-size and page-count limits before parsing native PDF data.
        try:
            size_bytes = os.path.getsize(self.pdf_path)
        except OSError as exc:
            raise ValueError(f"Unable to read PDF: {self.pdf_path}") from exc
        max_bytes = getattr(config, "MAX_PDF_BYTES", 50 * 1024 * 1024)
        if size_bytes > max_bytes:
            raise ValueError(
                f"PDF is too large ({size_bytes} bytes; limit {max_bytes} bytes)."
            )

        doc = fitz.open(self.pdf_path)
        try:  # always close doc in finally
            max_pages = getattr(config, "MAX_PDF_PAGES", 1000)
            page_count = doc.page_count
            if page_count > max_pages:
                # doc.close()
                raise ValueError(
                    f"PDF has too many pages ({page_count}; limit {max_pages})."
                )

            # Start deadline before parsing and parse in bounded page batches.
            # page_chunks = pymupdf4llm.to_text(self.pdf_path, page_chunks=True, show_progress=True)
            # deadline = time.monotonic() + getattr(config, "MAX_EXTRACTION_SECONDS", 600)
            deadline = time.monotonic() + getattr(config, "MAX_EXTRACTION_SECONDS", 600)
            batch_size = getattr(config, "EXTRACTION_PAGE_BATCH", 10)
            page_chunks = []
            for batch_start in range(0, page_count, batch_size):
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        "PDF extraction timed out. The document is too large to process safely."
                    )
                batch_pages = list(range(batch_start, min(batch_start + batch_size, page_count)))
                batch_chunks = pymupdf4llm.to_text(
                    doc,  # pages= is 0-based
                    pages=batch_pages,
                    page_chunks=True,
                    show_progress=False,
                )
                page_chunks.extend(batch_chunks)
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        "PDF extraction timed out. The document is too large to process safely."
                    )

            results = []
            for chunk in page_chunks:
                # Abort extraction if the processing budget is exceeded.
                if time.monotonic() > deadline:
                    # doc.close()
                    raise TimeoutError(
                        "PDF extraction timed out. The document is too large to process safely."
                    )
                page_num = chunk["metadata"]["page_number"]
                text = chunk["text"].strip()

                has_images = bool(doc[page_num - 1].get_images())
                if len(text) < 20 and has_images:   # likely a scanned page
                    # text = self._ocr_page(page_num)
                    text = self._ocr_page(page_num, deadline)
                elif len(text) < 20:
                    print(f"[Extraction] page {page_num} skipped (near-empty, no images)")

                if text: # Text is extracted or OCR returned the text 
                    results.append((page_num, text))
            
            # doc.close()
            return results
        finally:
            doc.close()