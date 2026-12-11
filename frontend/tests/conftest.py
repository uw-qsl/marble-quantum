"""pytest's setup for the front end's tests: the import paths of the oracle and the front end; the shared helpers are
helpers.py."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tests' / 'oracle'))
sys.path.insert(0, str(ROOT))
