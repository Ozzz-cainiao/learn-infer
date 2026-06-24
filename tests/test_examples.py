import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_step01_help_runs_without_loading_model() -> None:
    result = subprocess.run(
        [sys.executable, "examples/step01_single_request.py", "--help"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--model-id" in result.stdout
    assert "--device" in result.stdout


def test_step02_help_runs_without_loading_model() -> None:
    result = subprocess.run(
        [sys.executable, "examples/step02_profile_prefill_decode.py", "--help"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--max-new-tokens" in result.stdout
    assert "--device" in result.stdout


def test_step03_help_runs_without_loading_model() -> None:
    result = subprocess.run(
        [sys.executable, "examples/step03_static_batch.py", "--help"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert "--new-tokens" in result.stdout
    assert "--prompts" in result.stdout
