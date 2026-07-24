"""Make the project root importable so `import langgraph_port` works in CI."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
