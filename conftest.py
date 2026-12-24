"""One stub server for the whole run, emptied before each test."""

import json
import sys
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from anthropic import Anthropic
from openai import OpenAI

ROOT = Path(__file__).parent
sys.path[:0] = [str(ROOT), *(str(folder) for folder in sorted((ROOT / "recipes").iterdir()))]

from stub.server import serve  # noqa: E402


class Stub:
    def __init__(self, address: str) -> None:
        self.address = address
        self.anthropic = Anthropic(base_url=address, api_key="stub", max_retries=0)
        self.openai = OpenAI(base_url=f"{address}/v1", api_key="stub", max_retries=0)

    def _post(self, path: str, body: Any) -> None:
        data = json.dumps(body).encode()
        urllib.request.urlopen(urllib.request.Request(f"{self.address}/_stub/{path}", data)).close()

    def reset(self) -> None:
        self._post("reset", {})

    def script(self, *steps: dict[str, Any]) -> None:
        """What the next answers will be, in order. After the last one the stub answers "ok"."""
        self._post("script", steps)

    def options(self, **options: Any) -> None:
        self._post("options", options)

    def log(self) -> list[dict[str, Any]]:
        """Every request received since the last reset."""
        with urllib.request.urlopen(f"{self.address}/_stub/log") as response:
            return json.load(response)


@pytest.fixture(scope="session")
def _stub() -> Iterator[Stub]:
    server, address = serve()
    yield Stub(address)
    server.shutdown()


@pytest.fixture
def stub(_stub: Stub) -> Stub:
    _stub.reset()
    return _stub
