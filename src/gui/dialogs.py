"""Popup dialogs: indexing progress, generation options, API key and model settings."""
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QProgressBar,
    QPushButton, QSpinBox, QVBoxLayout,
)

import exporter
import services
from core import Store, Worker
from core import retain_worker


class IndexDialog(QDialog):
    def __init__(self, path, force, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Index document")
        self.setModal(True)
        self.setMinimumWidth(440)
        self.path, self.force = path, force
        self.result_doc = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(10)
        title = QLabel(Path(path).name)
        title.setObjectName("H2")
        title.setWordWrap(True)
        self.stage = QLabel("Starting")
        self.stage.setObjectName("Muted")
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setTextVisible(False)
        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.setObjectName("FeedbackBad")
        self.error.hide()
        self.btn = QPushButton("Cancel")
        self.btn.clicked.connect(self._cancel)
        row = QHBoxLayout()
        row.addStretch()
        row.addWidget(self.btn)
        for w in (title, self.stage, self.bar, self.error):
            lay.addWidget(w)
        lay.addSpacing(6)
        lay.addLayout(row)

        self.worker = Worker(services.index_document, path, force, parent=self)
        self.worker.progress.connect(self._on_progress)
        self.worker.done.connect(self._on_done)
        self.worker.failed.connect(self._on_failed)
        QTimer.singleShot(0, self.worker.start)

    def _on_progress(self, pct, msg):
        self.bar.setValue(pct)
        self.stage.setText(msg)

    def _on_done(self, doc):
        self.result_doc = doc
        self.accept()

    def _on_failed(self, msg):
        if msg == "Cancelled":
            self.reject()
            return
        self.error.setText(msg)
        self.error.show()
        self.stage.setText("Indexing failed")
        self.btn.setText("Close")
        self.btn.clicked.disconnect()
        self.btn.clicked.connect(self.reject)

    def _cancel(self):
        self.btn.setEnabled(False)
        self.stage.setText("Cancelling")
        self.worker.cancel()

    def reject(self):
        if self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(3000)
            if self.worker.isRunning():
                retain_worker(self.worker)  # disconnect UI and keep alive until finished
        super().reject()


class GenerateDialog(QDialog):
    # Accept and default a subject for taxonomy selection.
    # def __init__(self, doc_name: str, parent=None):
    def __init__(self, doc_name, parent=None, subject = ""):
        super().__init__(parent)
        self.setWindowTitle("Generate questions")
        self.setMinimumWidth(440)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)
        t = QLabel(doc_name)
        t.setObjectName("H2")
        lay.addWidget(t)

        form = QFormLayout()
        form.setSpacing(10)
        form.setLabelAlignment(Qt.AlignLeft)
        self.n = QSpinBox()
        self.n.setRange(1, 50)
        self.n.setValue(10)
        self.diff = QComboBox()
        self.diff.addItems(services.DIFFICULTIES)
        # Let users choose the taxonomy subject; infer from filename by default.
        self.subject = QComboBox()
        subjects = services.list_subjects()
        self.subject.addItems(subjects)
        inferred = subject or services.infer_subject(doc_name)
        if inferred in subjects:
            self.subject.setCurrentText(inferred)
        self.method = QComboBox()
        self.method.addItems(services.RETRIEVAL_METHODS)
        self.n_opts = QSpinBox()
        self.n_opts.setRange(3, 4)
        self.n_opts.setValue(4)
        self.topic = QLineEdit()
        self.topic.setPlaceholderText("Optional, e.g. a chapter or concept")
        form.addRow("Number of questions", self.n)
        form.addRow("Options per question", self.n_opts)
        form.addRow("Difficulty", self.diff)
        # Show subject selector in the form.
        # Taxonomy disabled: keep Subject widget code but hide/omit it from the form.
        # form.addRow("Subject", self.subject)
        self.subject.hide()
        form.addRow("Retrieval method", self.method)
        form.addRow("Focus topic", self.topic)
        lay.addLayout(form)

        # Inform users that document excerpts leave the device.
        privacy = QLabel(
            "Privacy note: document excerpts and your focus topic are sent to the "
            "selected LLM provider. Do not use confidential documents without approval."
        )
        privacy.setObjectName("Muted")
        privacy.setWordWrap(True)
        lay.addWidget(privacy)

        row = QHBoxLayout()
        row.addStretch()
        cancel = QPushButton("Cancel")
        go = QPushButton("Generate")
        go.setProperty("primary", True)
        go.setDefault(True)
        cancel.clicked.connect(self.reject)
        go.clicked.connect(self.accept)
        row.addWidget(cancel)
        row.addWidget(go)
        lay.addSpacing(4)
        lay.addLayout(row)

    def values(self):
        # Include the selected subject in options passed to taxonomy loading.
        # return services.GenOptions(
        #     n=self.n.value(), difficulty=self.diff.currentText(),
        #     retrieval=self.method.currentText(), topic=self.topic.text().strip(),
        #     n_options=self.n_opts.value())
        return services.GenOptions(
            n=self.n.value(), difficulty=self.diff.currentText(),
            retrieval=self.method.currentText(), topic=self.topic.text().strip(),
            n_options=self.n_opts.value(), subject=self.subject.currentText().strip())


class SettingsDialog(QDialog):
    """BYOK: provider, model, optional endpoint, and API key."""

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.setWindowTitle("API key and model")
        self.setMinimumWidth(500)
        self._test_worker = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)
        lay.addWidget(self._h2("Language model"))

        form = QFormLayout()
        form.setSpacing(10)
        self.provider = QComboBox()
        self.provider.addItems(list(services.PROVIDERS))
        self.model = QComboBox()
        self.model.setEditable(True)
        self.base_url = QLineEdit()
        self.base_url.setPlaceholderText("https://your-endpoint/v1")
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.Password)
        self.btn_show = QPushButton("Show")
        self.btn_show.setCheckable(True)
        self.btn_show.toggled.connect(self._toggle_show)
        key_row = QHBoxLayout()
        key_row.setSpacing(6)
        key_row.addWidget(self.key, 1)
        key_row.addWidget(self.btn_show)
        form.addRow("Provider", self.provider)
        form.addRow("Model", self.model)
        form.addRow("Endpoint", self.base_url)
        form.addRow("API key", key_row)
        lay.addLayout(form)

        self.note = QLabel()
        self.note.setObjectName("Muted")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)

        self.result = QLabel("")
        self.result.setWordWrap(True)
        lay.addWidget(self.result)

        row = QHBoxLayout()
        self.btn_test = QPushButton("Test connection")
        self.btn_remove = QPushButton("Remove saved key")
        self.btn_test.clicked.connect(self._test)
        self.btn_remove.clicked.connect(self._remove)
        row.addWidget(self.btn_test)
        row.addWidget(self.btn_remove)
        row.addStretch()
        cancel = QPushButton("Cancel")
        save = QPushButton("Save")
        save.setProperty("primary", True)
        save.setDefault(True)
        cancel.clicked.connect(self.reject)
        save.clicked.connect(self._save)
        row.addWidget(cancel)
        row.addWidget(save)
        lay.addSpacing(4)
        lay.addLayout(row)

        # self.provider.setCurrentText(store.get("provider", "Anthropic"))
        self.provider.setCurrentText(store.get("provider", "Groq"))
        self.provider.currentTextChanged.connect(self._load_provider)
        self._load_provider(self.provider.currentText())

    @staticmethod
    def _h2(text):
        l = QLabel(text)
        l.setObjectName("H2")
        return l

    def _toggle_show(self, on):
        self.key.setEchoMode(QLineEdit.Normal if on else QLineEdit.Password)
        self.btn_show.setText("Hide" if on else "Show")

    def _load_provider(self, name):
        info = services.PROVIDERS[name]
        self.model.clear()
        self.model.addItems(info["models"])
        saved = self.store.get("model/" + name)
        if saved:
            self.model.setCurrentText(saved)
        self.base_url.setEnabled(info["custom_url"])
        self.base_url.setText(self.store.get("base_url/" + name, "") if info["custom_url"] else "")
        self.key.clear()
        has = self.store.has_api_key(name)
        self.key.setPlaceholderText("A key is saved. Type to replace it." if has else info["hint"])
        self.btn_remove.setEnabled(has)
        self.result.setText("")
        if self.store.secure_available:
            self.note.setText("Keys are stored in your operating system keychain. They are never written to the settings file.")
        else:
            self.note.setText("The keyring package is not installed, so keys are kept in memory for this session only "
                              "and are never written to disk. Install it with: pip install keyring")

    def _test(self):
        name = self.provider.currentText()
        key = self.key.text().strip() or self.store.get_api_key(name)
        self.result.setObjectName("Muted")
        self.result.setText("Testing")
        self.btn_test.setEnabled(False)
        w = Worker(services.test_connection, name, self.model.currentText().strip(), key,
                   self.base_url.text().strip(), parent=self)
        w.done.connect(lambda msg: self._test_done(True, msg))
        w.failed.connect(lambda msg: self._test_done(False, msg))
        self._test_worker = w
        w.start()

    def _test_done(self, ok, msg):
        self.result.setObjectName("FeedbackOk" if ok else "FeedbackBad")
        self.result.style().unpolish(self.result)
        self.result.style().polish(self.result)
        self.result.setText(msg)
        self.btn_test.setEnabled(True)

    def _remove(self):
        self.store.delete_api_key(self.provider.currentText())
        self._load_provider(self.provider.currentText())

    def _save(self):
        name = self.provider.currentText()
        self.store.set("provider", name)
        self.store.set("model/" + name, self.model.currentText().strip())
        if services.PROVIDERS[name]["custom_url"]:
            # Original unchecked URL store (commented, not deleted).
            # self.store.set("base_url/" + name, self.base_url.text().strip())
            # Validate before persisting; show inline error instead of closing.
            try:
                safe_base_url = services.validate_base_url(
                    self.base_url.text().strip(), name
                )
            except ValueError as exc:
                self.result.setObjectName("FeedbackBad")
                self.result.style().unpolish(self.result)
                self.result.style().polish(self.result)
                self.result.setText(str(exc))
                return
            self.store.set("base_url/" + name, safe_base_url)
        if self.key.text().strip():
            self.store.set_api_key(name, self.key.text().strip())
        self.accept()

    def reject(self):
        if self._test_worker and self._test_worker.isRunning():
            self._test_worker.cancel()
            self._test_worker.wait(3000)
            if self._test_worker.isRunning():
                retain_worker(self._test_worker)  # disconnect UI and keep alive until finished
                self._test_worker = None
        super().reject()


class ExportDialog(QDialog):
    """Choose what to export: PDF papers (optionally several sets) or JSON."""

    def __init__(self, doc_name, questions, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.pool = len(exporter.available(questions))
        self.setWindowTitle("Export questions")
        self.setMinimumWidth(500)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 18, 20, 18)
        lay.setSpacing(12)
        t = QLabel(doc_name)
        t.setObjectName("H2")
        lay.addWidget(t)
        flagged = len(questions) - self.pool
        info = QLabel(f"{self.pool} of {len(questions)} questions can be exported"
                      + (f" ({flagged} flagged and excluded)." if flagged else "."))
        info.setObjectName("Muted")
        lay.addWidget(info)

        form = QFormLayout()
        form.setSpacing(10)
        self.fmt = QComboBox()
        self.fmt.addItems(["PDF", "JSON"])
        self.title = QLineEdit(doc_name)
        self.per = QSpinBox()
        self.per.setRange(1, max(1, self.pool))
        self.per.setValue(max(1, min(10, self.pool)))
        self.sets = QSpinBox()
        self.sets.setRange(1, 26)
        self.shuffle = QCheckBox("Shuffle question and option order")
        self.shuffle.setChecked(True)
        self.instr = QLineEdit()
        self.instr.setPlaceholderText("Optional, e.g. Choose one answer per question.")
        self.key = QCheckBox("Include answer key")
        self.key.setChecked(True)
        self.expl = QCheckBox("Include explanations in the key")
        self.expl.setChecked(True)
        self.folder = QLineEdit(str(store.get("export_dir", str(Path.home()))))
        browse = QPushButton("Browse")
        browse.clicked.connect(self._browse)
        frow = QHBoxLayout()
        frow.setSpacing(6)
        frow.addWidget(self.folder, 1)
        frow.addWidget(browse)
        form.addRow("Format", self.fmt)
        form.addRow("Title", self.title)
        form.addRow("Questions per paper", self.per)
        form.addRow("Number of sets", self.sets)
        form.addRow("", self.shuffle)
        form.addRow("Instructions", self.instr)
        form.addRow("", self.key)
        form.addRow("", self.expl)
        form.addRow("Save to", frow)
        lay.addLayout(form)

        self.hint = QLabel()
        self.hint.setObjectName("Muted")
        self.hint.setWordWrap(True)
        lay.addWidget(self.hint)
        self.error = QLabel("")
        self.error.setObjectName("FeedbackBad")
        self.error.setWordWrap(True)
        self.error.hide()
        lay.addWidget(self.error)

        row = QHBoxLayout()
        row.addStretch()
        cancel = QPushButton("Cancel")
        self.go = QPushButton("Export")
        self.go.setProperty("primary", True)
        self.go.setDefault(True)
        self.go.setEnabled(self.pool > 0)
        cancel.clicked.connect(self.reject)
        self.go.clicked.connect(self._accept)
        row.addWidget(cancel)
        row.addWidget(self.go)
        lay.addSpacing(4)
        lay.addLayout(row)

        self.sets.valueChanged.connect(self._update)
        self.key.toggled.connect(self._update)
        self.fmt.currentTextChanged.connect(self._update)
        self._update()

    def _update(self, *_):
        multi = self.sets.value() > 1
        if multi:
            self.shuffle.setChecked(True)
        self.shuffle.setEnabled(not multi)
        self.expl.setEnabled(self.key.isChecked())
        pdf = self.fmt.currentText() == "PDF"
        self.instr.setEnabled(pdf)
        names = "paper and key PDFs" if pdf else "JSON files"
        self.hint.setText(
            f"Each set is an independent random sample with its own order, written as separate {names}. "
            "Options like \"All of the above\" keep their position."
            if multi else
            ("Writes one paper PDF and one key PDF." if pdf else "Writes one JSON file.")
            + " Options like \"All of the above\" keep their position when shuffling.")

    def _browse(self):
        d = QFileDialog.getExistingDirectory(self, "Choose folder", self.folder.text())
        if d:
            self.folder.setText(d)

    def _accept(self):
        if not self.folder.text().strip():
            self.error.setText("Choose a folder to save to.")
            self.error.show()
            return
        self.store.set("export_dir", self.folder.text().strip())
        self.accept()

    def values(self):
        return dict(
            out_dir=self.folder.text().strip(), title=self.title.text().strip() or "MCQ paper",
            instructions=self.instr.text().strip(), per_paper=self.per.value(),
            n_sets=self.sets.value(), shuffle=self.shuffle.isChecked(),
            fmt=self.fmt.currentText().lower(), include_key=self.key.isChecked(),
            key_explanations=self.expl.isChecked())
