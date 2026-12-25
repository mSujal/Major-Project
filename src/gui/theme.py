"""
Theme definitions (dark / light) and the application stylesheet.

All colours live in PALETTES. The stylesheet is one template; switching theme
re-renders it with the other palette. Nothing else in the app hardcodes colours.
"""
from string import Template

from PySide6.QtGui import QColor, QPalette

PALETTES = {
    "dark": {
        "bg": "#111315",
        "surface": "#181b1f",
        "surface2": "#1f2328",
        "hover": "#252a31",
        "border": "#2a2f36",
        "text": "#e4e7eb",
        "muted": "#8a929c",
        "icon": "#aab1ba",
        "accent": "#4f8fdd",
        "accent_hover": "#6aa3e8",
        "accent_soft": "rgba(79,143,221,0.16)",
        "on_accent": "#ffffff",
        "success": "#4fae86",
        "success_soft": "rgba(79,174,134,0.14)",
        "danger": "#d86a63",
        "danger_soft": "rgba(216,106,99,0.14)",
        "easy": "#4fae86", "easy_soft": "rgba(79,174,134,0.14)",
        "medium": "#d9a441", "medium_soft": "rgba(217,164,65,0.14)",
        "hard": "#d86a63", "hard_soft": "rgba(216,106,99,0.14)",
    },
    "light": {
        "bg": "#f3f4f6",
        "surface": "#ffffff",
        "surface2": "#f1f3f5",
        "hover": "#e8ebef",
        "border": "#d9dde3",
        "text": "#1c2128",
        "muted": "#626b77",
        "icon": "#4a525c",
        "accent": "#2c6cb8",
        "accent_hover": "#245a9b",
        "accent_soft": "rgba(44,108,184,0.10)",
        "on_accent": "#ffffff",
        "success": "#2a8a60",
        "success_soft": "rgba(42,138,96,0.10)",
        "danger": "#c2433b",
        "danger_soft": "rgba(194,67,59,0.08)",
        "easy": "#2a8a60", "easy_soft": "rgba(42,138,96,0.10)",
        "medium": "#9a6b12", "medium_soft": "rgba(154,107,18,0.10)",
        "hard": "#c2433b", "hard_soft": "rgba(194,67,59,0.08)",
    },
}

QSS = Template("""
* { font-size: 13px; }
QWidget { color: $text; }
QMainWindow, QDialog { background: $bg; }
QLabel { background: transparent; }
QToolTip { background: $surface; color: $text; border: 1px solid $border; padding: 4px 6px; }

/* ---- header / menu ---- */
#Header { background: $surface; border-bottom: 1px solid $border; }
QMenuBar { background: transparent; }
QMenuBar::item { padding: 6px 10px; border-radius: 5px; background: transparent; }
QMenuBar::item:selected { background: $hover; }
QMenu { background: $surface; border: 1px solid $border; padding: 4px; }
QMenu::item { padding: 6px 22px 6px 14px; border-radius: 4px; }
QMenu::item:selected { background: $accent_soft; }
QMenu::separator { height: 1px; background: $border; margin: 4px 6px; }
#FileName { font-weight: 600; }

/* ---- sidebar ---- */
#Sidebar { background: $surface; border-right: 1px solid $border; }
#SidebarTitle { font-weight: 600; }
QListWidget { background: transparent; border: none; outline: 0; }
QListWidget::item { border-radius: 6px; margin: 1px 8px; }
QListWidget::item:hover { background: $hover; }
QListWidget::item:selected { background: $accent_soft; }
#DocName { font-weight: 500; }
#DocMeta, #Muted { color: $muted; }

/* ---- main pane ---- */
#Navigator { background: $surface; border-left: 1px solid $border; }
#MainPane { background: $bg; }
#Toolbar { background: $bg; border-bottom: 1px solid $border; }
#H2 { font-size: 16px; font-weight: 600; }
#EmptyTitle { font-size: 15px; font-weight: 600; }
QScrollArea { background: $bg; border: none; }
#ScrollInner { background: transparent; }

/* ---- cards ---- */
#Card { background: $surface; border: 1px solid $border; border-radius: 8px; }
#Card[flagged="true"] { border: 1px solid $medium; }
#QNum { font-weight: 600; color: $muted; }
#QText { font-size: 14px; font-weight: 500; }
#Chip { background: $surface2; border: 1px solid $border; border-radius: 4px;
        padding: 1px 8px; color: $muted; font-size: 11px; }
#Chip[diff="Easy"] { color: $easy; background: $easy_soft; border: 1px solid $easy; }
#Chip[diff="Medium"] { color: $medium; background: $medium_soft; border: 1px solid $medium; }
#Chip[diff="Hard"] { color: $hard; background: $hard_soft; border: 1px solid $hard; }
#Option { background: $surface2; border: 1px solid $border; border-radius: 6px; }
#Option[state="correct"] { border: 1px solid $success; background: $success_soft; }
#OptLetter { color: $muted; font-weight: 600; }
#OptLetterCorrect { color: $success; font-weight: 700; }
#CorrectTag { color: $success; font-weight: 600; }
#SectionLabel { color: $muted; font-weight: 600; }
#FeedbackOk { color: $success; font-weight: 600; }
#FeedbackBad { color: $danger; font-weight: 600; }
#Reveal { border-top: 1px solid $border; }
#Source { background: $surface2; border-left: 2px solid $accent; padding: 8px 10px; color: $muted; }

/* ---- inputs ---- */
QLineEdit, QComboBox, QSpinBox {
    background: $surface2; border: 1px solid $border; border-radius: 6px; padding: 5px 8px;
    selection-background-color: $accent; selection-color: $on_accent;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus { border: 1px solid $accent; }
QLineEdit:disabled, QComboBox:disabled { color: $muted; }
QComboBox QAbstractItemView {
    background: $surface; border: 1px solid $border; selection-background-color: $accent_soft;
    selection-color: $text; outline: 0;
}

/* ---- buttons ---- */
QPushButton {
    background: $surface2; border: 1px solid $border; border-radius: 6px; padding: 6px 14px;
}
QPushButton:hover { border: 1px solid $muted; }
QPushButton:disabled { color: $muted; background: $surface; }
QPushButton[primary="true"] { background: $accent; border: 1px solid $accent; color: $on_accent; }
QPushButton[primary="true"]:hover { background: $accent_hover; border: 1px solid $accent_hover; }
QPushButton[primary="true"]:disabled { background: $surface2; border: 1px solid $border; color: $muted; }
QPushButton[link="true"] { background: transparent; border: none; color: $accent; padding: 2px 0; text-align: left; }
QPushButton[link="true"]:hover { color: $accent_hover; }
QToolButton { background: transparent; border: 1px solid transparent; border-radius: 6px; padding: 5px; }
QToolButton:hover { background: $hover; }

/* ---- progress / status / scroll ---- */
QProgressBar { background: $surface2; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }
QProgressBar::chunk { background: $accent; border-radius: 3px; }
QStatusBar { background: $surface; border-top: 1px solid $border; }
QStatusBar::item { border: none; }
#StatusText { color: $muted; }
#StatusChip { background: $surface2; border: 1px solid $border; border-radius: 4px; padding: 1px 8px; color: $muted; }
QSplitter::handle { background: $border; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: $border; border-radius: 3px; min-height: 28px; }
QScrollBar::handle:vertical:hover { background: $muted; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar:horizontal { height: 0; }
""")


def build_qss(mode: str) -> str:
    return QSS.substitute(PALETTES[mode])


def build_palette(mode: str) -> QPalette:
    p = PALETTES[mode]
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(p["bg"]))
    pal.setColor(QPalette.WindowText, QColor(p["text"]))
    pal.setColor(QPalette.Base, QColor(p["surface2"]))
    pal.setColor(QPalette.AlternateBase, QColor(p["surface"]))
    pal.setColor(QPalette.Text, QColor(p["text"]))
    pal.setColor(QPalette.Button, QColor(p["surface2"]))
    pal.setColor(QPalette.ButtonText, QColor(p["text"]))
    pal.setColor(QPalette.Highlight, QColor(p["accent"]))
    pal.setColor(QPalette.HighlightedText, QColor(p["on_accent"]))
    pal.setColor(QPalette.PlaceholderText, QColor(p["muted"]))
    return pal
