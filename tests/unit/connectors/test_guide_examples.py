"""docs/custom-connectors.md: its Python samples form one program, and that program runs.

The blocks are concatenated into a module and imported; the worked examples are then exercised, and the
conformance suites the guide shows are run against its connectors in a subprocess.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx
import pytest

from atliq.agents.context import RunContext
from atliq.errors import ConnectorError

DOC = Path(__file__).resolve().parents[3] / "docs" / "custom-connectors.md"
TEXT = DOC.read_text(encoding="utf-8")


def python_blocks(text: str) -> list[str]:
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.S | re.M)


@pytest.fixture(scope="module")
def guide_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("guide")
    (directory / "guide_examples.py").write_text("\n\n".join(python_blocks(TEXT)) + "\n", encoding="utf-8")
    return directory


@pytest.fixture(scope="module")
def guide(guide_dir: Path) -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location("guide_examples", guide_dir / "guide_examples.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["guide_examples"] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop("guide_examples", None)


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def ctx(call_id: str = "c-1") -> RunContext[Any]:
    return RunContext(deps=None, run_id="run-1", step_id="step-1", call_id=call_id, idempotency_key="key-" + call_id)


class TestTheGuideItself:
    def test_has_the_documented_sections(self) -> None:
        for heading in (
            "When to write one",
            "Choosing a kind",
            "Anatomy",
            "A source that pages through a REST API",
            "A retriever backed by an external search service",
            "A toolkit that generates tools from a service description",
            "Combining a custom retriever with a hosted pipeline",
            "Using connectors in specs",
            "Testing with the conformance suite",
            "Packaging and versioning",
            "Deploying",
        ):
            assert heading in TEXT, heading
        for term in ("FusionRetriever", "CONNECTOR_NOT_AVAILABLE", "atliq.connectors", "atliq init connector", "SecretStr"):
            assert term in TEXT, term

    def test_every_kind_is_in_the_table(self) -> None:
        from atliq.connectors import kinds

        for kind in kinds.KINDS:
            assert f"| `{kind}` |" in TEXT, kind

    def test_python_blocks_are_present_and_form_one_valid_module(self, guide_dir: Path) -> None:
        blocks = python_blocks(TEXT)
        assert len(blocks) >= 8
        compile((guide_dir / "guide_examples.py").read_text(encoding="utf-8"), "guide_examples.py", "exec")


class TestSource:
    def test_pages_through_the_api_and_yields_documents(self, guide: ModuleType) -> None:
        assert len(guide.documents) == 7 and guide.documents[0].title == "Article 1"
        pages = sorted({r.url.params["page"] for r in guide.REQUESTS if r.url.path == "/api/articles"})
        assert pages == ["1", "2", "3"], "all three pages were fetched"
        assert guide.documents[0].metadata == {"kind": "faq"} and guide.documents[0].external_id == "1"

    def test_secrets_are_redacted(self, guide: ModuleType) -> None:
        s = guide.AcmeArticlesSource(api_key="acme-demo-key", client=guide.fake_client())
        assert "acme-demo-key" not in repr(s) and "acme-demo-key" not in s.config.model_dump_json()

    def test_http_failures_become_connector_errors(self, guide: ModuleType) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503 if request.headers["authorization"].endswith("down") else 401)

        for key, retryable in (("down", True), ("wrong", False)):
            s = guide.AcmeArticlesSource(api_key=key, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
            with pytest.raises(ConnectorError) as exc:
                s.items_sync()
            assert exc.value.retryable is retryable

    def test_owns_and_releases_the_client_it_creates(self, guide: ModuleType) -> None:
        s = guide.AcmeArticlesSource(api_key="acme-demo-key")

        async def go() -> None:
            await s.setup()
            first = s._client
            await s.setup()
            assert s._client is first and first is not None
            await s.close()
            await s.close()
            assert s._client is None
            await s.setup()  # usable again after close
            await s.close()

        run(go())


class TestRetriever:
    def test_hits_are_ordered_and_filtered(self, guide: ModuleType) -> None:
        assert guide.hits, "the example search returned nothing"
        scores = [h.score for h in guide.hits]
        assert scores == sorted(scores, reverse=True)
        assert all(h.metadata["kind"] == "faq" for h in guide.hits)

    def test_conditions_it_cannot_honour_raise(self, guide: ModuleType) -> None:
        r = guide.AcmeSearchRetriever(api_key="acme-demo-key", client=guide.fake_client())
        with pytest.raises(ConnectorError, match="only 'eq'"):
            r.retrieve_sync(["article"], {"kind": {"any_of": ["faq"]}}, 3, None)
        with pytest.raises(ConnectorError, match="cannot filter on 'owner'"):
            r.retrieve_sync(["article"], {"owner": "me"}, 3, None)

    def test_queries_are_merged_without_duplicates(self, guide: ModuleType) -> None:
        r = guide.AcmeSearchRetriever(api_key="acme-demo-key", client=guide.fake_client())
        hits = r.retrieve_sync(["article", "thing"], None, 20, None)
        ids = [h.chunk_id for h in hits]
        assert len(ids) == len(set(ids)) == 7


class TestToolkit:
    def test_tools_are_generated_from_the_description(self, guide: ModuleType) -> None:
        assert [(t.name, t.side_effects) for t in guide.toolkit.tools()] == [
            ("get_order", "read"),
            ("list_orders", "read"),
            ("cancel_order", "write"),
        ]
        schema = {t.name: t.parameters for t in guide.toolkit.tools()}
        assert schema["get_order"]["required"] == ["order_id"]
        assert schema["list_orders"]["properties"]["status"]["enum"] == ["shipped", "processing"]

    def test_generated_tools_call_the_service_with_run_headers_and_an_idempotency_key_for_writes(self, guide: ModuleType) -> None:
        tools = {t.name: t for t in guide.toolkit.tools()}
        before = len(guide.REQUESTS)
        assert run(tools["get_order"].invoke(ctx("c-read"), {"order_id": "O-1"})) == {"order_id": "O-1", "status": "shipped"}
        assert run(tools["cancel_order"].invoke(ctx("c-write"), {"order_id": "O-1"}))["status"] == "cancelled"
        read, write = guide.REQUESTS[before:]
        assert read.url.path == "/orders/O-1" and "idempotency-key" not in read.headers
        assert write.url.path == "/orders/O-1/cancel" and write.method == "POST"
        assert write.headers["idempotency-key"] == "key-c-write"
        assert write.headers["x-atliq-run-id"] == "run-1" and write.headers["authorization"] == "Bearer acme-demo-key"

    def test_arguments_are_validated_before_the_call(self, guide: ModuleType) -> None:
        tool = {t.name: t for t in guide.toolkit.tools()}["list_orders"]
        with pytest.raises(Exception, match="status"):
            run(tool.invoke(ctx(), {"status": "lost"}))

    def test_discovery_happens_in_setup_not_at_construction(self, guide: ModuleType) -> None:
        tk = guide.DescribedServiceToolkit(description=guide.ORDER_API, client=guide.fake_client())
        assert list(tk.tools()) == []
        run(tk.ensure_setup())
        assert len(tk.tools()) == 3
        run(tk.close())
        assert list(tk.tools()) == []

    def test_the_description_can_be_downloaded(self, guide: ModuleType) -> None:
        tk = guide.DescribedServiceToolkit(
            description_url="https://orders.acme.example/orders/spec", prefix="orders_", client=guide.fake_client()
        )
        run(tk.ensure_setup())
        assert [t.name for t in tk.tools()] == ["orders_get_order", "orders_list_orders", "orders_cancel_order"]

    def test_needs_a_description(self, guide: ModuleType) -> None:
        with pytest.raises(ConnectorError, match="description"):
            run(guide.DescribedServiceToolkit(client=guide.fake_client()).ensure_setup())


class TestFusionAndSpecs:
    def test_fusion_combines_hosted_and_custom_retrievers(self, guide: ModuleType) -> None:
        ids = [h.chunk_id for h in guide.fused]
        assert "handbook:1" in ids and any(i.startswith("acme-") for i in ids)

    def test_spec_resolution_uses_env_and_keeps_secrets_out(self, guide: ModuleType) -> None:
        assert type(guide.from_spec).__name__ == "AcmeSearchRetriever"
        assert guide.from_spec.config.api_key.get_secret_value() == "acme-demo-key"
        assert "acme-demo-key" not in repr(guide.from_spec)

    def test_hosted_services_refuse_custom_connectors(self, guide: ModuleType) -> None:
        assert guide.hosted_refusal.code == "CONNECTOR_NOT_AVAILABLE"

    def test_the_toolkit_resolves_from_a_spec_entry(self, guide: ModuleType) -> None:
        tk = guide.registry.resolve_stage(
            "toolkit",
            {"toolkit": "described-service", "config": {"description": guide.ORDER_API, "api_key": "${ACME_API_KEY}"}},
        )
        assert type(tk).__name__ == "DescribedServiceToolkit"


def test_the_conformance_suites_shown_in_the_guide_pass(guide_dir: Path, guide: ModuleType) -> None:
    (guide_dir / "test_guide_suites.py").write_text(
        "from guide_examples import TestAcmeArticlesSource, TestAcmeSearchRetriever, TestDescribedServiceToolkit  # noqa: F401\n",
        encoding="utf-8",
    )
    env = {k: v for k, v in os.environ.items() if k not in ("PYTEST_ADDOPTS", "PYTHONPATH")}
    env["PYTHONPATH"] = str(guide_dir)
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", str(guide_dir / "test_guide_suites.py")],
        cwd=guide_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-1500:]
    passed = int(re.search(r"(\d+) passed", proc.stdout).group(1))  # type: ignore[union-attr]
    assert passed >= 25, proc.stdout[-1500:]
    assert "failed" not in proc.stdout
    # the only skips are the documented ones: sync kinds / no invalid_config / not installed
    for line in proc.stdout.splitlines():
        if line.startswith("SKIPPED"):
            assert re.search(r"synchronous kind|invalid_config|entry-point group", line), line
