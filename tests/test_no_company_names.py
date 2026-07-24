"""Guard: no target-company names anywhere in the tracked repo text.

The blocklist is stored as sha256 digests, never plaintext, so this guard does
not itself publish the outreach target list (a real prior incident). Digests
cover the application this sketch was built around plus generic sensitive
tokens. Add a digest by running, locally:

    python -c "import hashlib;print(hashlib.sha256(b'name'.lower()).hexdigest())"
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# sha256 of lowercased forbidden tokens. Plaintext never appears here, so this
# file itself does not publish the blocked names.
_BLOCKED_DIGESTS = {
    # target company this sketch supports (never named in-repo)
    "7d35204e19f3c97232fb7116a81c98135ba499f0baae764b112c8ce0b0c69bfa",
}

_TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".toml", ".yml", ".yaml", ".cfg"}
_SKIP_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache", ".ruff_cache"}

# Tokenize into candidate words to hash; cheap and catches embedded mentions.
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]{2,}")


def _tracked_text_files():
    for p in ROOT.rglob("*"):
        if p.is_dir():
            continue
        if any(part in _SKIP_DIRS for part in p.parts):
            continue
        if p.suffix.lower() in _TEXT_SUFFIXES:
            yield p


def test_no_blocked_company_names_in_repo():
    offenders = []
    for path in _tracked_text_files():
        text = path.read_text(errors="ignore").lower()
        for word in set(_WORD.findall(text)):
            if hashlib.sha256(word.encode()).hexdigest() in _BLOCKED_DIGESTS:
                offenders.append(str(path.relative_to(ROOT)))
                break
    assert not offenders, f"Blocked token found in: {offenders}"
