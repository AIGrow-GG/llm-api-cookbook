"""The commands in the READMEs, run as a reader would, with the stub as the provider."""

import os
import shutil
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import pytest

from stub.server import DEFAULT_OPTIONS, serve

ROOT = Path(__file__).parents[1]
RECIPES = sorted(folder.name for folder in (ROOT / "recipes").iterdir() if folder.name[:2] != "12")
MODELS = ("claude-haiku-5-5", "gpt-6-luna")
BEFORE_THE_MODEL = {"06": ["README.md"], "09": ["How long is this?"]}
LIST = {"text": '{"elements": [{"number": 1, "symbol": "H"}]}'}
CASES = [
    (recipe, language, model)
    for recipe in RECIPES
    for language in ("py", "ts")
    for model in MODELS
    if "claude" in model or recipe[:2] != "11"  # recipe 11 speaks to /v1/messages alone
]


def run(recipe: str, language: str, model: str) -> subprocess.CompletedProcess[str]:
    server, address = serve()
    state = server.RequestHandlerClass.state  # type: ignore[attr-defined]
    state.options = {**DEFAULT_OPTIONS, "batch_polls": -1}  # a batch is over at the first look
    state.script = [LIST] if recipe[:2] == "05" else []
    name = recipe[3:]
    program = ["node", f"{name}.ts"] if language == "ts" else [sys.executable, f"{name.replace('-', '_')}.py"]
    variables = {
        f"{prefix}_{variable}": value
        for prefix in ("LLM", "LLM_FALLBACK")
        for variable, value in (("BASE_URL", f"{address}/v1/"), ("API_KEY", "stub"))
    }
    try:
        return subprocess.run(
            [*program, *BEFORE_THE_MODEL.get(recipe[:2], []), model],
            cwd=ROOT / "recipes" / recipe,
            env={**os.environ, **variables},
            capture_output=True,
            text=True,
            timeout=60,
        )
    finally:
        server.shutdown()


@pytest.fixture(scope="module")
def runs():
    with ThreadPoolExecutor(4) as pool:
        ready = shutil.which("node") and (ROOT / "node_modules").exists()
        yield {case: pool.submit(run, *case) for case in CASES if case[1] == "py" or ready}


@pytest.mark.parametrize("case", CASES, ids="-".join)
def test_command(runs: dict[tuple[str, str, str], Future[subprocess.CompletedProcess[str]]], case):
    if case not in runs:
        pytest.skip("needs node and npm install")
    done = runs[case].result()
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip()
