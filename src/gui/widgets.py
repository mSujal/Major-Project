"""Reusable widgets for the main pane and sidebar."""
# Escape LLM/PDF text used in rich-text tooltips.
import html
from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton,
    QScrollArea, QStackedWidget,
    QVBoxLayout, QWidget,
)

import services


def _repolish(w):
    w.style().unpolish(w)
    w.style().polish(w)


class EmptyState(QWidget):
    def __init__(self, binder, icon, title, body, button_text=None, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignCenter)
        lay.setSpacing(8)
        ic = QLabel()
        ic.setAlignment(Qt.AlignCenter)
        binder.bind(ic, icon, 40, "muted")
        t = QLabel(title)
        t.setObjectName("EmptyTitle")
        t.setAlignment(Qt.AlignCenter)
        b = QLabel(body)
        b.setObjectName("Muted")
        b.setAlignment(Qt.AlignCenter)
        b.setWordWrap(True)
        b.setMaximumWidth(380)
        lay.addWidget(ic)
        lay.addWidget(t)
        lay.addWidget(b, 0, Qt.AlignHCenter)
        self.button = None
        if button_text:
            self.button = QPushButton(button_text)
            self.button.setProperty("primary", True)
            lay.addSpacing(10)
            lay.addWidget(self.button, 0, Qt.AlignHCenter)


class DocItem(QWidget):
    """Two-line sidebar entry: display name + meta."""

    def __init__(self, doc, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(1)
        name = QLabel(doc.name)
        name.setObjectName("DocName")
        meta = QLabel(f"{doc.pages} pages, {doc.chunks} chunks")
        meta.setObjectName("DocMeta")
        lay.addWidget(name)
        lay.addWidget(meta)
        self.setToolTip(doc.path)


class NavItem(QWidget):
    """Entry in the right-hand question navigator."""

    def __init__(self, index, mcq, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(1)
        name = QLabel(f"Question {index}")
        name.setObjectName("DocName")
        meta_row = QHBoxLayout()
        meta_row.setSpacing(6)
        meta_row.setContentsMargins(0, 0, 0, 0)
        if mcq.difficulty:
            d = QLabel(mcq.difficulty)
            d.setObjectName("Chip")
            d.setProperty("diff", mcq.difficulty)
            meta_row.addWidget(d)
        pages = services.format_pages(mcq.page_start, mcq.page_end)
        if pages:
            p = QLabel(pages)
            p.setObjectName("DocMeta")
            meta_row.addWidget(p)
        meta_row.addStretch()
        lay.addWidget(name)
        lay.addLayout(meta_row)
        # Original rich-text-capable tooltip (commented, not deleted).
        # self.setToolTip(mcq.question)
        # Escape untrusted question text before setting tooltip.
        self.setToolTip(html.escape(mcq.question))


class OptionRow(QFrame):
    """Static answer option. The correct one is highlighted."""

    def __init__(self, letter, text, correct=False, parent=None):
        super().__init__(parent)
        self.setObjectName("Option")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setProperty("state", "correct" if correct else None)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(12)
        lt = QLabel(letter)
        lt.setObjectName("OptLetterCorrect" if correct else "OptLetter")
        lt.setFixedWidth(16)
        tx = QLabel(text)
        tx.setWordWrap(True)
        # Render untrusted option text as plain text.
        tx.setTextFormat(Qt.PlainText)
        tx.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(lt, 0, Qt.AlignTop)
        lay.addWidget(tx, 1)
        if correct:
            tag = QLabel("Correct answer")
            tag.setObjectName("CorrectTag")
            lay.addWidget(tag, 0, Qt.AlignTop)


class QuestionCard(QFrame):
    """One generated question with its answer, explanation and source."""
    flag_toggled = Signal(bool)

    def __init__(self, index, mcq, parent=None):
        super().__init__(parent)
        self.setObjectName("Card")
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.mcq = mcq

        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(12)

        head = QHBoxLayout()
        num = QLabel(f"Question {index}")
        num.setObjectName("QNum")
        head.addWidget(num)
        head.addStretch()
        self.btn_flag = QPushButton()
        self.btn_flag.setProperty("link", True)
        self.btn_flag.setCheckable(True)
        self.btn_flag.setCursor(Qt.PointingHandCursor)
        self.btn_flag.setToolTip("Flagged questions are left out of exports")
        self.btn_flag.setChecked(mcq.flagged)
        self.btn_flag.toggled.connect(self._on_flag)
        self._on_flag(mcq.flagged, emit=False)
        head.addWidget(self.btn_flag)
        for text, diff in ((mcq.difficulty, mcq.difficulty),
                           (services.format_pages(mcq.page_start, mcq.page_end), None)):
            if text:
                chip = QLabel(text)
                chip.setObjectName("Chip")
                if diff:
                    chip.setProperty("diff", diff)
                head.addWidget(chip)
        lay.addLayout(head)

        q = QLabel(mcq.question)
        q.setObjectName("QText")
        q.setWordWrap(True)
        # Render untrusted question text as plain text.
        q.setTextFormat(Qt.PlainText)
        q.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(q)

        for i, opt in enumerate(mcq.options):
            lay.addWidget(OptionRow(chr(65 + i), opt, correct=(i == mcq.answer_index)))

        if mcq.explanation or mcq.source_chunk:
            box = QFrame()
            box.setObjectName("Reveal")
            rl = QVBoxLayout(box)
            rl.setContentsMargins(0, 12, 0, 0)
            rl.setSpacing(8)
            if mcq.explanation:
                head_l = QLabel("Explanation")
                head_l.setObjectName("SectionLabel")
                body = QLabel(mcq.explanation)
                body.setWordWrap(True)
                # Render untrusted explanation as plain text.
                body.setTextFormat(Qt.PlainText)
                body.setTextInteractionFlags(Qt.TextSelectableByMouse)
                rl.addWidget(head_l)
                rl.addWidget(body)
            if mcq.source_chunk:
                self.btn_source = QPushButton("Show source passage")
                self.btn_source.setProperty("link", True)
                self.btn_source.setCursor(Qt.PointingHandCursor)
                self.btn_source.clicked.connect(self._toggle_source)
                self.source = QLabel(mcq.source_chunk)
                self.source.setObjectName("Source")
                self.source.setWordWrap(True)
                # Render untrusted source passage as plain text.
                self.source.setTextFormat(Qt.PlainText)
                self.source.setTextInteractionFlags(Qt.TextSelectableByMouse)
                self.source.hide()
                rl.addWidget(self.btn_source, 0, Qt.AlignLeft)
                rl.addWidget(self.source)
            lay.addWidget(box)

    def _on_flag(self, on, emit=True):
        self.mcq.flagged = bool(on)
        self.btn_flag.setText("Flagged, excluded from export" if on else "Flag")
        self.setProperty("flagged", "true" if on else "false")
        _repolish(self)
        if emit:
            self.flag_toggled.emit(bool(on))

    def _toggle_source(self):
        show = not self.source.isVisible()
        self.source.setVisible(show)
        self.btn_source.setText("Hide source passage" if show else "Show source passage")


class QuizView(QWidget):
    """Toolbar + scrolling list of question cards (or an empty state)."""
    stats_changed = Signal(int)  # total
    generate_requested = Signal()
    export_requested = Signal()
    flags_changed = Signal()

    def __init__(self, binder, parent=None):
        super().__init__(parent)
        self.cards = []
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        bar = QFrame()
        bar.setObjectName("Toolbar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(24, 12, 24, 12)
        left = QVBoxLayout()
        left.setSpacing(1)
        title = QLabel("Questions")
        title.setObjectName("H2")
        self.sub = QLabel("")
        self.sub.setObjectName("Muted")
        left.addWidget(title)
        left.addWidget(self.sub)
        # Remind users that generated content is untrusted until reviewed.
        self.review_note = QLabel("AI-generated — review before use")
        self.review_note.setObjectName("Muted")
        left.addWidget(self.review_note)
        bl.addLayout(left)
        bl.addStretch()
        self.btn_export = QPushButton("Export")
        binder.bind(self.btn_export, "export", 16)
        self.btn_export.clicked.connect(self.export_requested)
        bl.addWidget(self.btn_export)
        self.btn_generate = QPushButton("Generate")
        self.btn_generate.setProperty("primary", True)
        binder.bind(self.btn_generate, "play", 16, "onaccent")
        bl.addWidget(self.btn_generate)
        self.btn_generate.clicked.connect(self.generate_requested)
        root.addWidget(bar)

        self.stack = QStackedWidget()
        self.empty = EmptyState(
            binder, "list", "No questions yet",
            "Generate multiple-choice questions from the selected document. "
            "Each comes with the correct answer, an explanation and the source passage.",
            "Generate questions")
        self.empty.button.clicked.connect(self.generate_requested)
        self.stack.addWidget(self.empty)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        inner = QWidget()
        inner.setObjectName("ScrollInner")
        outer = QHBoxLayout(inner)
        outer.setContentsMargins(24, 20, 24, 24)
        col = QWidget()
        col.setMaximumWidth(900)
        self.col_lay = QVBoxLayout(col)
        self.col_lay.setContentsMargins(0, 0, 0, 0)
        self.col_lay.setSpacing(14)
        self.col_lay.addStretch()
        outer.addStretch(1)
        outer.addWidget(col, 100)
        outer.addStretch(1)
        self.scroll.setWidget(inner)
        self.inner = inner

        page = QWidget()
        pl = QHBoxLayout(page)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(0)
        pl.addWidget(self.scroll, 1)

        nav = QFrame()
        nav.setObjectName("Navigator")
        nav.setFixedWidth(200)
        nl = QVBoxLayout(nav)
        nl.setContentsMargins(0, 12, 0, 8)
        nl.setSpacing(8)
        nt = QLabel("Jump to question")
        nt.setObjectName("SidebarTitle")
        nt_row = QHBoxLayout()
        nt_row.setContentsMargins(14, 0, 8, 0)
        nt_row.addWidget(nt)
        nl.addLayout(nt_row)
        self.nav_list = QListWidget()
        self.nav_list.itemClicked.connect(self._jump)
        self.nav_list.itemActivated.connect(self._jump)
        nl.addWidget(self.nav_list, 1)
        pl.addWidget(nav)
        self.stack.addWidget(page)
        self.scroll.verticalScrollBar().valueChanged.connect(self._sync_nav)
        root.addWidget(self.stack, 1)
        self._refresh()

    def set_questions(self, questions):
        for c in self.cards:
            c.setParent(None)
            c.deleteLater()
        self.cards = []
        for i, m in enumerate(questions, 1):
            card = QuestionCard(i, m)
            self.col_lay.insertWidget(self.col_lay.count() - 1, card)
            card.flag_toggled.connect(lambda _on: self.flags_changed.emit())
            self.cards.append(card)
        self.nav_list.clear()
        for i, m in enumerate(questions, 1):
            item = QListWidgetItem()
            nw = NavItem(i, m)
            item.setSizeHint(nw.sizeHint())
            self.nav_list.addItem(item)
            self.nav_list.setItemWidget(item, nw)
        self.scroll.verticalScrollBar().setValue(0)
        if self.cards:
            self.nav_list.setCurrentRow(0)
        self._refresh()

    def _jump(self, item):
        row = self.nav_list.row(item)
        if 0 <= row < len(self.cards):
            y = self.cards[row].mapTo(self.inner, QPoint(0, 0)).y()
            self.scroll.verticalScrollBar().setValue(max(0, y - 14))

    def _sync_nav(self, value):
        """Highlight the question currently at the top of the viewport."""
        if not self.cards:
            return
        sb = self.scroll.verticalScrollBar()
        current = 0
        for i, c in enumerate(self.cards):
            if c.mapTo(self.inner, QPoint(0, 0)).y() - 40 <= value:
                current = i
        if sb.maximum() and value >= sb.maximum() - 2:
            current = len(self.cards) - 1
        if self.nav_list.currentRow() != current:
            self.nav_list.blockSignals(True)
            self.nav_list.setCurrentRow(current)
            self.nav_list.blockSignals(False)
            self.nav_list.scrollToItem(self.nav_list.item(current))

    def flagged_count(self):
        return sum(1 for c in self.cards if c.mcq.flagged)

    def set_busy(self, busy):
        self.btn_generate.setEnabled(not busy)
        self.btn_export.setEnabled(not busy and bool(self.cards))

    def _refresh(self):
        n = len(self.cards)
        self.stack.setCurrentIndex(1 if n else 0)
        self.sub.setText(f"{n} questions" if n else "")
        self.btn_export.setEnabled(bool(n))
        self.stats_changed.emit(n)
