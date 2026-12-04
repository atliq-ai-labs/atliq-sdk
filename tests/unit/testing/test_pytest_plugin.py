from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]


def test_fixtures_and_marker_in_a_real_pytest_run(pytester: pytest.Pytester, tmp_path: Path) -> None:
    (pytester.path / "cases.jsonl").write_text(
        json.dumps({"id": "a", "input": "2+2", "expected": "4"}) + "\n" + json.dumps({"id": "b", "input": "3+3", "expected": "6"}) + "\n",
        encoding="utf-8",
    )
    pytester.makepyfile(
        textwrap.dedent(
            '''
            import pytest
            from atliq.agents import Agent
            from atliq.testing import MockModel, text


            @pytest.fixture
            def atliq_target():
                answers = {"2+2": "4", "3+3": "6"}
                return Agent(MockModel(lambda m: text(answers[m[-1].text])))


            @pytest.mark.atliq_eval("cases.jsonl")
            def test_dataset(atliq_eval_report):
                assert atliq_eval_report.total == 2 and atliq_eval_report.pass_rate == 1.0


            def test_mock_model_fixture(mock_model):
                model = mock_model([text("hi")])
                assert model.name == "mock"


            def test_run_agent_fixture(run_agent):
                agent = Agent(MockModel([]))
                assert run_agent(agent, "hello", script=[text("hey")]).output == "hey"
            '''
        )
    )
    result = pytester.runpytest("-p", "no:cacheprovider")
    result.assert_outcomes(passed=3)


def test_marker_is_required_for_the_report_fixture(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
        def test_missing(atliq_eval_report):
            pass
        """
    )
    result = pytester.runpytest("-p", "no:cacheprovider")
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*atliq_eval('dataset.jsonl')*"])
