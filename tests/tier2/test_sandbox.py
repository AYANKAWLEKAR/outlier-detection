from __future__ import annotations

from typing import Any

import pytest

from agentfw.tier2.sandbox import UnsafeSandboxError, require_isolated


class _Box:
    def __init__(self, name: str, isolated: bool) -> None:
        self.name = name
        self._isolated = isolated

    def describe(self) -> dict[str, Any]:
        return {"isolated": self._isolated, "digest": f"d-{self.name}"}


def test_require_isolated_returns_each_description_by_name() -> None:
    out = require_isolated([_Box("fs", True), _Box("github", True)])  # type: ignore[list-item]
    assert out == {
        "fs": {"isolated": True, "digest": "d-fs"},
        "github": {"isolated": True, "digest": "d-github"},
    }


def test_require_isolated_refuses_any_box_that_is_not() -> None:
    with pytest.raises(UnsafeSandboxError, match="github"):
        require_isolated([_Box("fs", True), _Box("github", False)])  # type: ignore[list-item]
