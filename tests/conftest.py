import re
import shutil
from pathlib import Path

import pytest

from popper.corpus.model import Corpus

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "corpora" / "dd-real"


@pytest.fixture(scope="session")
def corpus() -> Corpus:
    if not (CORPUS_DIR / "manifest.json").exists():
        pytest.skip("real corpus missing: run `popper corpus build` (see README)")
    return Corpus.load(CORPUS_DIR)


@pytest.fixture()
def corpus_copy(tmp_path) -> Path:
    """Writable copy of the real corpus (docs + manifest + packed; raw archives symlinked) for tamper/erratum tests."""
    dst = tmp_path / "corpus"
    shutil.copytree(CORPUS_DIR, dst, ignore=shutil.ignore_patterns("raw"))
    (dst / "raw").symlink_to(CORPUS_DIR / "raw")
    return dst


def sentence(text: str, lo=60, hi=220) -> str:
    m = re.search(r"[A-Z][^.!?]{%d,%d}[.!?]" % (lo, hi), text)
    return m.group(0) if m else text[:lo + 40]


def real_para(corpus: Corpus, pid: str, skip: int = 0):
    """A real paragraph block of paper pid with a clean sentence; returns (anchor, sentence)."""
    seen = 0
    for b in corpus.docs[pid].blocks:
        if b.kind == "para" and 200 < len(b.text) < 900 and "[CITE]" not in sentence(b.text) and re.search(r"[A-Z][^.!?]{60,220}[.!?]", b.text):
            if seen == skip:
                return b.anchor, sentence(b.text)
            seen += 1
    raise AssertionError("no paragraph found")


def real_cell(corpus: Corpus, pid: str):
    from popper.verify.numbers import parse_number
    for b in corpus.docs[pid].blocks:
        if b.kind == "table":
            rows = b.table["rows"]
            for r in range(1, len(rows)):
                for c in range(1, len(rows[r])):
                    p = parse_number(rows[r][c])
                    if p and p.uncertainty is not None and 10 < p.value < 99:
                        return f"{b.anchor}.r{r}.c{c}", rows[r][c], p
    raise AssertionError("no numeric cell")
