import importlib.util
import sys
from pathlib import Path

_GUI_DIR = Path(__file__).resolve().parent / "src" / "gui"
if str(_GUI_DIR) not in sys.path:
    sys.path.insert(0, str(_GUI_DIR))

_spec = importlib.util.spec_from_file_location("rag_mcq_gui_main", _GUI_DIR / "main.py")
_gui_main = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gui_main)

if __name__ == "__main__":
    _gui_main.main()
