"""Subprocess integration test verifying CLI search runs from a saved index alone."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = REPO_ROOT / "index"
QUERIES_FILE = REPO_ROOT / "queries.json"


@pytest.mark.skipif(
    not (INDEX_DIR / "embeddings.npy").is_file() or not (INDEX_DIR / "metadata.json").is_file(),
    reason="Persisted index/ not built yet; run 'python main.py index --videos videos --out index' first.",
)
def test_search_runs_in_fresh_process_without_videos_dir(tmp_path: Path) -> None:
    # Copy only index/ and queries.json into an isolated temp directory (no videos/ present).
    isolated_index = tmp_path / "isolated_index"
    shutil.copytree(INDEX_DIR, isolated_index)
    isolated_queries = tmp_path / "queries.json"
    shutil.copy2(QUERIES_FILE, isolated_queries)
    isolated_out = tmp_path / "answers.json"

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "main.py"),
            "search",
            "--index",
            str(isolated_index),
            "--queries",
            str(isolated_queries),
            "--out",
            str(isolated_out),
            "--device",
            "cpu",
        ],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"CLI search failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    input_queries = json.loads(isolated_queries.read_text(encoding="utf-8"))
    answers = json.loads(isolated_out.read_text(encoding="utf-8"))
    assert isinstance(answers, list)
    assert len(answers) == len(input_queries)

    for q, ans in zip(input_queries, answers):
        assert ans["id"] == q["id"]
        assert ans["status"] == "FOUND"
        assert isinstance(ans["video_id"], str) and len(ans["video_id"]) > 0
        assert isinstance(ans["time_s"], (int, float)) and ans["time_s"] >= 0.0
        assert isinstance(ans["score"], (int, float)) and -1.0 <= ans["score"] <= 1.0
