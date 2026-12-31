import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for folder in ("ml", "app", "scripts"):
    sys.path.insert(0, str(ROOT / folder))
