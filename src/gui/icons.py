"""
Minimal line icons drawn with QPainter (no image assets, recolourable per theme).
Icons are drawn on a 24x24 grid.
"""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap


def _poly(path, pts, close=False):
    path.moveTo(*pts[0])
    for p in pts[1:]:
        path.lineTo(*p)
    if close:
        path.closeSubpath()


def _draw(name, p: QPainter, color: QColor):
    pth = QPainterPath()
    if name == "open":
        _poly(pth, [(3, 6), (9, 6), (11, 8.5), (21, 8.5), (21, 19), (3, 19)], True)
    elif name == "file":
        _poly(pth, [(6, 3), (14, 3), (19, 8), (19, 21), (6, 21)], True)
        _poly(pth, [(14, 3), (14, 8), (19, 8)])
    elif name == "settings":
        for y, kx in ((7, 9), (12, 15), (17, 8)):
            _poly(pth, [(4, y), (kx - 2.4, y)])
            _poly(pth, [(kx + 2.4, y), (20, y)])
            pth.addEllipse(QPointF(kx, y), 2.2, 2.2)
    elif name == "key":
        pth.addEllipse(QPointF(8, 15), 4, 4)
        _poly(pth, [(11, 12), (20, 3)])
        _poly(pth, [(16.5, 6.5), (18.5, 8.5)])
    elif name == "theme":
        pth.addEllipse(QPointF(12, 12), 8, 8)
        p.setPen(QPen(color, 1.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(color)
        p.drawPie(QRectF(4, 4, 16, 16), 90 * 16, 180 * 16)
        p.setBrush(Qt.NoBrush)
    elif name == "play":
        _poly(pth, [(8, 5), (19, 12), (8, 19)], True)
    elif name == "check":
        _poly(pth, [(5, 12.5), (10, 17.5), (19, 7)])
    elif name == "reset":
        pth.arcMoveTo(QRectF(5, 5, 14, 14), 40)
        pth.arcTo(QRectF(5, 5, 14, 14), 40, 280)
        _poly(pth, [(17.4, 3.5), (17.4, 7.5), (13.4, 7.5)])
    elif name == "search":
        pth.addEllipse(QPointF(11, 11), 6, 6)
        _poly(pth, [(15.5, 15.5), (20, 20)])
    elif name == "close":
        _poly(pth, [(6, 6), (18, 18)])
        _poly(pth, [(18, 6), (6, 18)])
    elif name == "plus":
        _poly(pth, [(12, 5), (12, 19)])
        _poly(pth, [(5, 12), (19, 12)])
    elif name == "list":
        for y in (7, 12, 17):
            _poly(pth, [(8, y), (20, y)])
            pth.addEllipse(QPointF(4.6, y), 0.6, 0.6)
    elif name == "export":
        _poly(pth, [(12, 15), (12, 3)])
        _poly(pth, [(7.5, 7.5), (12, 3), (16.5, 7.5)])
        _poly(pth, [(5, 13), (5, 20), (19, 20), (19, 13)])
    elif name == "docs":
        _poly(pth, [(8, 3), (15, 3), (19, 7), (19, 17), (8, 17)], True)
        _poly(pth, [(5, 7), (5, 21), (14, 21)])
    p.drawPath(pth)


def make_icon(name: str, color: str, size: int = 18) -> QIcon:
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(size / 24.0, size / 24.0)
    c = QColor(color)
    p.setPen(QPen(c, 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    _draw(name, p, c)
    p.end()
    return QIcon(pm)


def make_pixmap(name: str, color: str, size: int = 18) -> QPixmap:
    return make_icon(name, color, size).pixmap(size, size)


class IconBinder:
    """Keeps track of widgets that show an icon so a theme switch can recolour them."""

    ROLE_KEYS = {"normal": "icon", "muted": "muted", "accent": "accent", "onaccent": "on_accent"}

    def __init__(self, pal: dict):
        self.pal = pal
        self.items = []  # (widget, name, size, role)

    def bind(self, widget, name: str, size: int = 18, role: str = "normal"):
        self.items.append((widget, name, size, role))
        self._apply(widget, name, size, role)

    def set_palette(self, pal: dict):
        self.pal = pal
        alive = []
        for w, n, s, r in self.items:
            try:
                self._apply(w, n, s, r)
                alive.append((w, n, s, r))
            except RuntimeError:  # widget already deleted
                pass
        self.items = alive

    def _apply(self, w, name, size, role):
        color = self.pal[self.ROLE_KEYS[role]]
        if hasattr(w, "setIcon"):
            w.setIcon(make_icon(name, color, size))
            if hasattr(w, "setIconSize"):
                from PySide6.QtCore import QSize
                w.setIconSize(QSize(size, size))
        else:
            w.setPixmap(make_pixmap(name, color, size))
