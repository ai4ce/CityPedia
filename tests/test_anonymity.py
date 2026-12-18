"""The tracked tree holds no private path, address or internal name.

Generic patterns are listed here. Strings that are private themselves (names, user ids)
are read from the untracked file `.anonymity_denylist`, one per line, when it exists.

`README.md` is a signed file: it carries the author list, so the denylist strings are not
applied to it. The generic patterns apply to it, and every other file gets both lists.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THIS = Path(__file__).relative_to(ROOT).as_posix()
SIGNED = ("README.md",)  # may hold the names of the authors, and nothing else that is private
PATTERNS = [
    r"/scratch/",
    r"/home/",
    r"/vast/",
    r"[\w.+-]+@[\w-]+\.[\w.-]+",  # e-mail addresses
    r"cityvibe",
    r"nyctmc",
    r"task-?0\d[a-z]",  # internal task names
    r"slurm|apptainer",
]


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )  # fmt: skip
    return [f for f in out.stdout.splitlines() if f not in (THIS, "uv.lock", "LICENSE")]


def test_no_private_string_in_the_tree():
    deny = ROOT / ".anonymity_denylist"
    extra = [re.escape(s) for s in deny.read_text().split()] if deny.exists() else []
    generic = re.compile("|".join(PATTERNS), re.IGNORECASE)
    private = re.compile("|".join(PATTERNS + extra), re.IGNORECASE)
    hits = []
    for name in tracked_files():
        pattern = generic if name in SIGNED else private
        try:
            text = (ROOT / name).read_text()
        except UnicodeDecodeError:  # a binary file
            continue
        hits += [f"{name}:{n}: {m.group()}" for n, line in enumerate(text.splitlines(), 1)
                 for m in pattern.finditer(line)]  # fmt: skip
        if pattern.search(name):
            hits.append(f"{name}: file name")
    assert not hits, "\n".join(hits)
