# GUI status: RAG MCQ Studio, v1

Handoff notes for whoever (human or AI) continues this work. v1 is an **interface only**.
Every backend call is a stub in `services.py`; the user wires their own pipeline in.

## Run

    pip install -r requirements.txt   # needs PySide6; reportlab for PDF export; keyring optional
    python main.py

Framework: PySide6 (Qt 6). Single main window, popups for everything else.

## Purpose

Authoring tool for **teachers** to generate MCQs from indexed PDFs. It is not a quiz-taking app: no
answer selection, checking or scoring.

## Change log

- v1.0 first build: layout, themes, BYOK, popups, stub services.
- v1.4 export (PDF and JSON only; Word was dropped). File > Export questions (Ctrl+E) or the Export button in
  the question toolbar opens `ExportDialog` (`dialogs.py`): format, title, questions per paper, number of sets
  (1-26, each an independent random sample with its own question/option order), shuffle, instructions, answer
  key (+ explanations), output folder (remembered in `QSettings` as `export_dir`). Runs in `core.Worker`.
  `exporter.py` has no Qt imports: PDF writes `<title>[_SetX]_paper.pdf` and `_key.pdf` (needs `reportlab`,
  imported lazily); JSON writes one `<title>[_SetX].json` per set, with answer/difficulty/source/explanation only
  when "Include answer key" is on. Options like "All of the above" keep their position when shuffling.
  Each card has a **Flag** toggle (`MCQ.flagged`, session only); flagged questions get an amber border, are
  counted in the status bar and are never exported.
- v1.3 difficulty colour coding: Easy = green, Medium = amber, Hard = red, as tinted chips on cards and in the
  navigator entries. Tokens `easy/medium/hard(+_soft)` in `theme.py`; QSS `#Chip[diff=...]`,
  Difficulty strings must be exactly Easy, Medium or Hard (case of first letter) for
  the colour to apply; anything else renders neutral.
- v1.2 question navigator: right-hand panel "Jump to question" listing every question (number, difficulty,
  page citation, full question as tooltip). Clicking an entry scrolls the main list to that card; scrolling
  the list highlights the current question in the navigator. Implemented in `QuizView` (`widgets.py`,
  `NavItem`, `_jump`, `_sync_nav`); style `#Navigator` in `theme.py`. Visible only when questions exist.
- v1.1 teacher view: removed answer selection, "Check answer", "Check all" and "Reset"; cards now show the
  correct option, explanation and collapsible source passage up front. `QuizView` is a legacy class name
  and now simply means "question list"; rename it (e.g. `QuestionListView`) if desired.



## Layout (matches the user's wireframe, plus right navigator)

| Region | Implementation |
|---|---|
| Top bar | `Header` frame in `main.py`: menu bar (File, Questions > Generate, View, Settings, Help) on the left; current file name, API-key button and theme toggle on the right |
| Sidebar | Indexed documents list with filter box and "+" (open PDF). Two-line item: display name, "N pages, M chunks" |
| Main pane | `QuizView` (`widgets.py`): toolbar (Generate) + scrolling question cards + right-hand question navigator (200 px). Empty states for "no document" and "no questions" |
| Status bar | Left: `Questions: N`, generation progress. Right: "Stub mode" chip, `Model: provider / model`, key status chip |

Popups (`dialogs.py`): `IndexDialog` (progress + cancel), `GenerateDialog` (count, options per
question, difficulty, retrieval method, focus topic), `SettingsDialog` (BYOK).

## Question card behaviour (teacher / authoring view)

The tool is for teachers generating questions, so there is no answer-checking. Each card is read-only and
shows everything at once: question, difficulty and page-citation chips, all options with the correct one
highlighted and tagged "Correct answer", an Explanation section, and a collapsible source passage
(the retrieved chunk) so the teacher can verify the question against the document.
Text is selectable for copy and paste. The toolbar has only "Generate". Questions are cached per document
for the session only.

## BYOK

- Providers: Anthropic, OpenAI, Google Gemini, Custom (OpenAI-compatible, with endpoint field). Model box is editable; the preset lists are suggestions and may be out of date.
- Keys are stored in the OS keychain via the optional `keyring` package. Without it, keys live in memory for the session only and are never written to disk. Environment variables (`ANTHROPIC_API_KEY`, etc.) are used as a fallback.
- Provider, model and endpoint are saved with `QSettings`. The key is never saved there.
- "Test connection" calls `services.test_connection` (stub).
- When `STUB_MODE = False`, Generate refuses to run without a key and opens a prompt to settings.

## Theming and style

- `theme.py` holds two palettes (dark, light) and one QSS template. No colours are hardcoded elsewhere.
- Single muted blue accent; green marks the correct answer, red is used for error messages; difficulty uses green / amber / red (see change log v1.3). System font stack, no emoji, no decorative fonts.
- Icons are drawn with QPainter in `icons.py` (line style, no image files) and recoloured on theme change through `IconBinder`.
- Choice persists across launches (`QSettings`, key `theme`).

## Files

    main.py       MainWindow, menus, document flow, generation flow, status bar
    widgets.py    EmptyState, DocItem, OptionRow, QuestionCard, QuizView
    dialogs.py    IndexDialog, GenerateDialog, SettingsDialog
    core.py       Store (settings + keys), Worker (QThread with progress/cancel)
    services.py   ALL backend hooks and data classes (stubs)
    theme.py      palettes + stylesheet
    icons.py      line icons + IconBinder
    exporter.py   paper building + PDF/JSON export (no Qt)

## What the user must wire (all in `services.py`)

| Function | Real implementation |
|---|---|
| `list_documents()` | Iterate `VectorStore.client.list_collections()`; read `metadata["source_path"]`; chunk count from `col.count()`. Page count needs to be stored at index time (not currently saved) |
| `is_indexed(path)` | `VectorStore.is_indexed(path)` |
| `index_document(path, force, progress)` | Extraction -> `LateChunking` stages -> `VectorStore.store`. Call `progress(pct, msg)` per stage. `force` -> `VectorStore.delete` first |
| `generate_mcqs(doc, opts, llm, progress)` | Retrieve with `opts.retrieval` (windowed / naive / BM25), call the LLM in `llm`, return `MCQ` objects with `page_start`, `page_end`, `source_chunk` |
| `test_connection(...)` | Minimal request to the provider; raise with a clear message on failure |
| `display_name(path)` | Controls sidebar naming; edit here only |

Then set `STUB_MODE = False`.

## Things to know before wiring

- `ragpipeline.py` was not readable when this was built, so the generation interface (`GenOptions`, `LLMConfig`, `MCQ`) is a proposal. Adapt the dataclasses to what the pipeline actually returns.
- Load the `LateChunking` model once for the whole app (e.g. a lazily created singleton inside `services.py`), not per call. It is slow to load.
- `services.py` must not import torch at module top-level if you want the window to open instantly; import inside functions.
- All long work runs in `core.Worker` (QThread). Backend functions receive `progress=` and should call it regularly; it raises `InterruptedError` on cancel, so do not swallow it.
- `vector_store.load()` does not return embeddings; `retrieval_eval.py` reads them from the Chroma collection directly. Do the same if you need them.
- Bugs noticed in `bm25_retriever.py` (not fixed, not part of the GUI): `vector_store.laod` typo and `chunk, pages =` assigned but `chunks` used in `build_bm25_for_pdf`.
- `icons.py` still contains unused `check` and `reset` glyphs; harmless, remove if not needed.
- Offscreen testing: `QT_QPA_PLATFORM=offscreen`; call `app.processEvents()` before `grab()` or card heights are captured before layout settles.

## Not in v1 (candidates for v2)

- Persisting generated questions (e.g. SQLite, or JSON next to the Chroma dir)
- More export formats (Word, Markdown, CSV, Moodle/QTI); persisting flags with the questions
- Edit a question in place, delete a question, regenerate a single question
- Optional "hide answers" toggle for a student-facing preview
- Drag and drop PDFs onto the window; remove-document action in the sidebar
- Cancel button for generation; per-question regenerate
- PDF viewer pane that jumps to the cited page
- Packaging (PyInstaller will be several GB with torch)
