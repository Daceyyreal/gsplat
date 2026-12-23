"""HANDOFF's text for the checkers: the live file and, if it is there, its archive (FINDINGS' process note of 2026-12-23).

``kaggle/HANDOFF.md`` holds the current state; ``kaggle/HANDOFF_ARCHIVE.md`` holds everything moved out of it, word for
word. A checker that quotes HANDOFF reads both, so it does not matter in which of the two a passage is. The archive is
optional: without it the text is the live file's alone. A missing live file is an error.
"""

import os

LIVE = os.path.join("kaggle", "HANDOFF.md")
ARCHIVE = os.path.join("kaggle", "HANDOFF_ARCHIVE.md")


def handoff_text(repo):
    """The live file's text, then the archive's if that file exists."""
    with open(os.path.join(repo, LIVE), encoding="utf-8") as f:
        text = f.read()
    path = os.path.join(repo, ARCHIVE)
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            text += "\n" + f.read()
    return text
