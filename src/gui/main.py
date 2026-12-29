"""
RAG MCQ Studio - desktop GUI (v1)

Run:  python main.py
Layout: header (menus + current file) | sidebar (indexed documents) | main pane (questions)
        | status bar (question count, model).
"""
import sys
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QFont, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMainWindow, QMenuBar, QMessageBox, QProgressBar, QSplitter,
    QStackedWidget, QToolButton, QVBoxLayout, QWidget,
)

import services
import theme
from core import Store, Worker
from core import retain_worker, running_retained_workers
import exporter
from dialogs import ExportDialog, GenerateDialog, IndexDialog, SettingsDialog
from icons import IconBinder
from widgets import DocItem, EmptyState, QuizView


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RAG MCQ Studio")
        self.resize(1260, 800)
        self.setMinimumSize(960, 600)

        self.store = Store()
        self.mode = self.store.get("theme", "dark")
        if self.mode not in theme.PALETTES:
            self.mode = "dark"
        self.binder = IconBinder(theme.PALETTES[self.mode])
        self.current = None
        self.questions = {}   # doc path -> list[MCQ] (session cache)
        self._worker = None

        self._build_ui()
        self._build_menus()
        self.apply_theme(self.mode)
        self.refresh_docs()
        self.update_status()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # header: menu bar + current file
        self.header = QFrame()
        self.header.setObjectName("Header")
        self.header.setFixedHeight(42)
        hl = QHBoxLayout(self.header)
        hl.setContentsMargins(8, 0, 12, 0)
        self.menubar = QMenuBar()
        self.menubar.setNativeMenuBar(False)
        hl.addWidget(self.menubar)
        hl.addStretch()
        self.file_icon = QLabel()
        self.binder.bind(self.file_icon, "file", 16, "muted")
        self.file_label = QLabel("No document open")
        self.file_label.setObjectName("FileName")
        self.btn_theme = QToolButton()
        self.btn_theme.setCursor(Qt.PointingHandCursor)
        self.btn_theme.clicked.connect(self.toggle_theme)
        self.binder.bind(self.btn_theme, "theme", 18)
        self.btn_keys = QToolButton()
        self.btn_keys.setToolTip("API key and model")
        self.btn_keys.setCursor(Qt.PointingHandCursor)
        self.btn_keys.clicked.connect(self.open_settings)
        self.binder.bind(self.btn_keys, "key", 18)
        hl.addWidget(self.file_icon)
        hl.addWidget(self.file_label)
        hl.addSpacing(10)
        hl.addWidget(self.btn_keys)
        hl.addWidget(self.btn_theme)
        root.addWidget(self.header)

        # body: sidebar | main
        split = QSplitter(Qt.Horizontal)
        split.setChildrenCollapsible(False)
        split.setHandleWidth(1)

        side = QFrame()
        side.setObjectName("Sidebar")
        side.setMinimumWidth(220)
        side.setMaximumWidth(380)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 10, 0, 8)
        sl.setSpacing(8)
        top = QHBoxLayout()
        top.setContentsMargins(14, 0, 8, 0)
        st = QLabel("Indexed documents")
        st.setObjectName("SidebarTitle")
        self.btn_open = QToolButton()
        self.btn_open.setToolTip("Open PDF (Ctrl+O)")
        self.btn_open.setCursor(Qt.PointingHandCursor)
        self.btn_open.clicked.connect(self.open_pdf)
        self.binder.bind(self.btn_open, "plus", 18)
        top.addWidget(st)
        top.addStretch()
        top.addWidget(self.btn_open)
        sl.addLayout(top)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText("Filter")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self._apply_filter)
        fw = QHBoxLayout()
        fw.setContentsMargins(10, 0, 10, 0)
        fw.addWidget(self.filter)
        sl.addLayout(fw)
        self.doc_list = QListWidget()
        self.doc_list.currentItemChanged.connect(self._on_doc_selected)
        sl.addWidget(self.doc_list, 1)
        self.side_empty = QLabel("No documents yet.\nOpen a PDF to index it.")
        self.side_empty.setObjectName("Muted")
        self.side_empty.setAlignment(Qt.AlignCenter)
        sl.addWidget(self.side_empty, 1)
        split.addWidget(side)

        main = QFrame()
        main.setObjectName("MainPane")
        ml = QVBoxLayout(main)
        ml.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        self.no_doc = EmptyState(
            self.binder, "docs", "No document selected",
            "Open a PDF to index it, or choose an indexed document from the sidebar.",
            "Open PDF")
        self.no_doc.button.clicked.connect(self.open_pdf)
        self.quiz = QuizView(self.binder)
        self.quiz.generate_requested.connect(self.generate)
        self.quiz.stats_changed.connect(self._on_stats)
        self.quiz.export_requested.connect(self.export_questions)
        self.quiz.flags_changed.connect(self.update_status)
        self.stack.addWidget(self.no_doc)
        self.stack.addWidget(self.quiz)
        ml.addWidget(self.stack)
        split.addWidget(main)
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([260, 1000])
        root.addWidget(split, 1)
        self.setCentralWidget(central)

        # status bar
        sb = self.statusBar()
        sb.setSizeGripEnabled(False)
        self.lbl_count = QLabel("Questions: 0")
        self.lbl_count.setObjectName("StatusText")
        self.lbl_progress = QLabel("")
        self.lbl_progress.setObjectName("StatusText")
        self.progress = QProgressBar()
        self.progress.setFixedWidth(160)
        self.progress.setTextVisible(False)
        self.progress.setRange(0, 100)
        self.progress.hide()
        self.chip_stub = QLabel("Stub mode")
        self.chip_stub.setObjectName("StatusChip")
        self.chip_stub.setToolTip("Backend functions in services.py are placeholders")
        self.lbl_model = QLabel("")
        self.lbl_model.setObjectName("StatusText")
        self.lbl_key = QLabel("")
        self.lbl_key.setObjectName("StatusChip")
        sb.addWidget(self.lbl_count)
        sb.addWidget(self.lbl_progress)
        sb.addWidget(self.progress)
        sb.addPermanentWidget(self.chip_stub)
        sb.addPermanentWidget(self.lbl_model)
        sb.addPermanentWidget(self.lbl_key)
        self.chip_stub.setVisible(services.STUB_MODE)

    def _build_menus(self):
        mb = self.menubar
        m = mb.addMenu("File")
        self._act(m, "Open PDF...", self.open_pdf, QKeySequence.Open)
        self._act(m, "Re-index current document", self.reindex)
        self._act(m, "Export questions...", self.export_questions, "Ctrl+E")
        m.addSeparator()
        self._act(m, "Quit", self.close, QKeySequence.Quit)
        m = mb.addMenu("Questions")
        self._act(m, "Generate...", self.generate, "Ctrl+G")
        m = mb.addMenu("View")
        self._act(m, "Toggle dark / light theme", self.toggle_theme, "Ctrl+T")
        m = mb.addMenu("Settings")
        self._act(m, "API key and model...", self.open_settings, "Ctrl+,")
        m = mb.addMenu("Help")
        self._act(m, "About", self.about)

    def _act(self, menu, text, slot, shortcut=None):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(shortcut)
        a.triggered.connect(lambda *_: slot())
        menu.addAction(a)
        return a

    # ------------------------------------------------------------------ theme
    def apply_theme(self, mode):
        self.mode = mode
        app = QApplication.instance()
        app.setPalette(theme.build_palette(mode))
        app.setStyleSheet(theme.build_qss(mode))
        self.binder.set_palette(theme.PALETTES[mode])
        self.btn_theme.setToolTip("Switch to light theme" if mode == "dark" else "Switch to dark theme")
        self.store.set("theme", mode)

    def toggle_theme(self):
        self.apply_theme("light" if self.mode == "dark" else "dark")

    # ------------------------------------------------------------------ documents
    def refresh_docs(self, select=None):
        self.doc_list.blockSignals(True)
        self.doc_list.clear()
        docs = services.list_documents()
        for d in docs:
            item = QListWidgetItem()
            item.setData(Qt.UserRole, d.path)
            # Store content-hash id alongside path for alias selection.
            item.setData(Qt.UserRole + 1, d.doc_id)
            w = DocItem(d)
            item.setSizeHint(w.sizeHint())
            self.doc_list.addItem(item)
            self.doc_list.setItemWidget(item, w)
        self.doc_list.blockSignals(False)
        self.doc_list.setVisible(bool(docs))
        self.side_empty.setVisible(not docs)
        self._apply_filter(self.filter.text())
        # Select by stored path or content-hash doc_id for duplicate/moved files.
        # target = select or (self.current.path if self.current else None)
        # for i in range(self.doc_list.count()):
        #     if self.doc_list.item(i).data(Qt.UserRole) == target:
        #         self.doc_list.setCurrentRow(i)
        #         return
        target_doc = services.get_document(select) if select else self.current
        target_id = target_doc.doc_id if target_doc else ""
        target_path = target_doc.path if target_doc else None
        for i in range(self.doc_list.count()):
            item = self.doc_list.item(i)
            if item.data(Qt.UserRole) == target_path or (
                target_id and item.data(Qt.UserRole + 1) == target_id
            ):
                self.doc_list.setCurrentRow(i)
                return
        if not docs:
            self._set_current(None)

    def _apply_filter(self, text):
        t = text.strip().lower()
        # Fetch documents once per filter pass instead of per row.
        # for i in range(self.doc_list.count()):
        #     it = self.doc_list.item(i)
        #     doc = services.get_document(it.data(Qt.UserRole))
        #     it.setHidden(bool(t) and (doc is None or t not in doc.name.lower()))
        docs = services.list_documents()
        by_path = {d.path: d for d in docs}
        by_id = {d.doc_id: d for d in docs}
        for i in range(self.doc_list.count()):
            it = self.doc_list.item(i)
            doc = by_path.get(it.data(Qt.UserRole)) or by_id.get(
                it.data(Qt.UserRole + 1)
            )
            it.setHidden(bool(t) and (doc is None or t not in doc.name.lower()))

    def _on_doc_selected(self, item, _prev):
        self._set_current(services.get_document(item.data(Qt.UserRole)) if item else None)

    def _set_current(self, doc):
        self.current = doc
        self.file_label.setText(doc.name if doc else "No document open")
        self.file_label.setToolTip(doc.path if doc else "")
        if doc is None:
            self.stack.setCurrentIndex(0)
            self.quiz.set_questions([])
        else:
            self.stack.setCurrentIndex(1)
            self.quiz.set_questions(self.questions.get(doc.path, []))
        self.update_status()

    def open_pdf(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open PDF", "", "PDF documents (*.pdf)")
        if not path:
            return
        if services.is_indexed(path):
            # Re-point the content-addressed index at this valid path before selecting it.
            # self.refresh_docs(select=path)
            # return
            # Remember old cache key before relink overwrites source_path.
            previous_paths = {
                d.doc_id: d.path for d in services.list_documents()
            }
            relinked = services.relink_document(path)
            # Move cached questions from the old path to the relinked path.
            if relinked:
                old_path = previous_paths.get(relinked.doc_id)
                if old_path and old_path != relinked.path:
                    cached = self.questions.pop(old_path, None)
                    if cached is not None:
                        self.questions[relinked.path] = cached
            self.refresh_docs(select=relinked.path if relinked else path)
            return
        self._run_index(path, force=False)

    def reindex(self):
        if self.current:
            self._run_index(self.current.path, force=True)

    def _run_index(self, path, force):
        dlg = IndexDialog(path, force, self)
        if dlg.exec() == IndexDialog.Accepted and dlg.result_doc:
            self.questions.pop(dlg.result_doc.path, None)
            self.refresh_docs(select=dlg.result_doc.path)
            self._set_current(dlg.result_doc)

    # ------------------------------------------------------------------ settings (BYOK)
    def open_settings(self):
        if SettingsDialog(self.store, self).exec():
            self.update_status()

    # ------------------------------------------------------------------ generation
    def generate(self):
        if not self.current or self._worker:
            return
        cfg = self.store.llm_config()
        if not services.STUB_MODE and not cfg.api_key:
            box = QMessageBox(self)
            box.setWindowTitle("API key required")
            box.setText(f"No API key is set for {cfg.provider}.")
            box.setInformativeText("Add a key in settings to generate questions.")
            go = box.addButton("Open settings", QMessageBox.AcceptRole)
            box.addButton("Cancel", QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() is go:
                self.open_settings()
            return
        # Infer default subject from the selected PDF path.
        # dlg = GenerateDialog(self.current.name, self)
        dlg = GenerateDialog(
            self.current.name, self, subject=services.infer_subject(self.current.path)
        )
        if not dlg.exec():
            return
        opts = dlg.values()
        doc = self.current
        self.quiz.set_busy(True)
        self.progress.setValue(0)
        self.progress.show()
        self._worker = Worker(services.generate_mcqs, doc, opts, cfg, parent=self)
        self._worker.progress.connect(lambda p, m: (self.progress.setValue(p), self.lbl_progress.setText(m)))
        self._worker.done.connect(lambda qs: self._gen_done(doc, qs))
        self._worker.failed.connect(self._gen_failed)
        self._worker.start()

    def _gen_cleanup(self):
        self.progress.hide()
        self.lbl_progress.setText("")
        self.quiz.set_busy(False)
        self._worker = None

    def _gen_done(self, doc, qs):
        self._gen_cleanup()
        self.questions[doc.path] = qs
        if self.current and self.current.path == doc.path:
            self.quiz.set_questions(qs)

    def _gen_failed(self, msg):
        self._gen_cleanup()
        if msg != "Cancelled":
            QMessageBox.warning(self, "Generation failed", msg)

    # ------------------------------------------------------------------ export
    def export_questions(self):
        qs = self.questions.get(self.current.path, []) if self.current else []
        if not qs or self._worker:
            return
        if not exporter.available(qs):
            QMessageBox.information(self, "Nothing to export", "All questions are flagged. Unflag some to export.")
            return
        dlg = ExportDialog(self.current.name, qs, self.store, self)
        if not dlg.exec():
            return
        v = dlg.values()
        self.quiz.set_busy(True)
        self.progress.setValue(0)
        self.progress.show()
        self._worker = Worker(self._do_export, qs, v, parent=self)
        self._worker.progress.connect(lambda p, m: (self.progress.setValue(p), self.lbl_progress.setText(m)))
        self._worker.done.connect(lambda files: self._export_done(files, v["out_dir"]))
        self._worker.failed.connect(self._export_failed)
        self._worker.start()

    @staticmethod
    def _do_export(qs, v, progress):
        return exporter.export_papers(qs, progress=progress, **v)

    def _export_done(self, files, out_dir):
        self._gen_cleanup()
        box = QMessageBox(self)
        box.setWindowTitle("Export complete")
        box.setText(f"Wrote {len(files)} file(s) to {out_dir}.")
        box.setInformativeText("\n".join(Path(f).name for f in files))
        open_btn = box.addButton("Open folder", QMessageBox.AcceptRole)
        box.addButton("Close", QMessageBox.RejectRole)
        box.exec()
        if box.clickedButton() is open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(out_dir))

    def _export_failed(self, msg):
        self._gen_cleanup()
        if "ImportError" in msg or "ModuleNotFoundError" in msg:
            msg += "\n\nInstall the PDF library with: pip install reportlab"
        if msg != "Cancelled":
            QMessageBox.warning(self, "Export failed", msg)

    # ------------------------------------------------------------------ status
    def _count_text(self):
        n, f = len(self.quiz.cards), self.quiz.flagged_count()
        return f"Questions: {n}" + (f" ({f} flagged)" if f else "")

    def _on_stats(self, total):
        self.lbl_count.setText(self._count_text())

    def update_status(self):
        cfg = self.store.llm_config()
        self.lbl_model.setText(f"Model: {cfg.provider} / {cfg.model or 'not set'}")
        self.lbl_key.setText("API key set" if cfg.api_key else "No API key")
        self.lbl_count.setText(self._count_text())

    def about(self):
        # Old placeholder text (commented, not deleted):
        # QMessageBox.about(self, "About RAG MCQ Studio",
        #                   "RAG MCQ Studio, version 1 (interface only).\n"
        #                   "Backend functions are stubs in services.py.")
        QMessageBox.about(
            self,
            "About RAG MCQ Studio",
            "RAG MCQ Studio, version 1.\n"
            "Index PDFs, generate multiple-choice questions, and export them as JSON or PDF.",
        )

    def closeEvent(self, e):
        # Never destroy a running QThread; detach and defer app exit until finished.
        workers = []
        if self._worker:
            workers.append(self._worker)
        for w in self.findChildren(Worker):
            if w not in workers and w.isRunning():
                workers.append(w)
        for w in running_retained_workers():
            if w not in workers:
                workers.append(w)
        for w in workers:
            w.cancel()
        for w in workers:
            w.wait(3000)
        still_running = [w for w in workers if w.isRunning()]
        if still_running:
            for w in still_running:
                retain_worker(w)
            self._worker = None
            app = QApplication.instance()
            if app is not None:
                app.setQuitOnLastWindowClosed(False)
                def _quit_when_done():
                    if not running_retained_workers():
                        app.quit()
                for w in still_running:
                    # w.finished.connect(app.quit)
                    w.finished.connect(_quit_when_done)
                _quit_when_done()  # cover finish during signal setup
        # Old closeEvent logic (commented, not deleted):
        # if self._worker:
        #     self._worker.cancel()
        #     self._worker.wait(3000)
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    f = QFont()
    f.setFamilies(["Segoe UI", "Inter", "SF Pro Text", "Helvetica Neue", "Arial"])
    f.setPointSize(10)
    app.setFont(f)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
