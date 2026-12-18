"""Подключение исходников без записи в каталоги участников."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ROLE3 = ROOT / "task3"
FULL_ROLE3 = (ROLE3 / "task3" / "agent.py").is_file()
if FULL_ROLE3 and (ROLE3 / "agent.py").is_file():
    raise ImportError("В task3 две версии agent.py. Оставьте одну структуру из README.")

# task2 и task3 у авторов являются namespace packages (PEP 420).
# Расширяем путь поиска только внутри процесса. Порядок важен для полного
# архива, в котором тоже присутствуют старые копии task1, task2 и task4.
_compat = str(ROOT / "task4" / "compat")
if _compat not in sys.path:
    sys.path.append(_compat)
if FULL_ROLE3 and str(ROLE3) not in sys.path:
    sys.path.append(str(ROLE3))
