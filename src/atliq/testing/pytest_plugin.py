"""pytest plugin: fixtures ``mock_model``, ``run_agent`` and ``atliq_eval_report``, and the ``atliq_eval`` marker.

>>> @pytest.fixture
... def atliq_target():
...     return my_agent                    # any AgentLike
>>> @pytest.mark.atliq_eval("cases.jsonl")
... def test_quality(atliq_eval_report):
...     assert atliq_eval_report.pass_rate >= 0.9
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from atliq.testing.mock import MockModel


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "atliq_eval(dataset, target='atliq_target', evaluators=None): run the JSONL dataset with EvalRunner against "
        "the named target fixture and provide the report as the `atliq_eval_report` fixture",
    )


@pytest.fixture
def mock_model() -> Callable[..., MockModel]:
    """Factory: ``mock_model([text("hi")])`` returns a ``MockModel`` replaying the script."""

    def make(script: Any, **kwargs: Any) -> MockModel:
        return MockModel(script, **kwargs)

    return make


@pytest.fixture
def run_agent() -> Callable[..., Any]:
    """``run_agent(agent, "input", script=[...])`` runs the agent synchronously with a ``MockModel`` swapped in."""

    def run(agent: Any, input: Any, script: Any = None, **kwargs: Any) -> Any:
        if script is None:
            return agent.run_sync(input, **kwargs)
        with agent.override(model=MockModel(script)):
            return agent.run_sync(input, **kwargs)

    return run


@pytest.fixture
def atliq_eval_report(request: pytest.FixtureRequest) -> Any:
    """The ``EvalReport`` for the dataset named by ``@pytest.mark.atliq_eval("dataset.jsonl")``.

    A relative dataset path is resolved against the test file. The target comes from the fixture named by
    ``target=`` (default ``atliq_target``); ``evaluators=[...]`` overrides the default ``Exact()``.
    """
    from atliq.testing.evals import evaluate_dataset_file

    marker = request.node.get_closest_marker("atliq_eval")
    if marker is None or not marker.args:
        pytest.fail("atliq_eval_report needs @pytest.mark.atliq_eval('dataset.jsonl')")
    path = Path(str(marker.args[0]))
    if not path.is_absolute():
        path = Path(str(request.node.fspath)).parent / path
    target = request.getfixturevalue(marker.kwargs.get("target", "atliq_target"))
    return evaluate_dataset_file(target, path, marker.kwargs.get("evaluators"))
