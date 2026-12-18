"""No Google API key may be committed to this (public) repository."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# "AIza" followed by the rest of a key. The pattern itself does not match.
GOOGLE_KEY = re.compile(rb"AIza[0-9A-Za-z_\-]{35}")


def test_no_google_api_key_in_tracked_files():
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).split(b"\0")
    offenders = [
        name.decode()
        for name in names
        if name and (ROOT / name.decode()).is_file() and GOOGLE_KEY.search((ROOT / name.decode()).read_bytes())
    ]
    assert offenders == []
