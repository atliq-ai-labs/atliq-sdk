"""The connector behaviour contract, enforced by the connector base classes."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import textwrap
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from atliq.agents.tools import FunctionTool
from atliq.connectors import (
    ConnectorConfig,
    EmbedderConnector,
    RetrieverConnector,
    SourceConnector,
    Toolkit,
)
from atliq.connectors.base import Connector
from atliq.errors import ConfigurationError, ConnectorError
from atliq.rag.protocols import Document, Hit
from atliq.testing.connectors import capture_connector_spans


class Probe(RetrieverConnector):
    """Records its lifecycle; ``behaviour`` decides what ``retrieve`` does."""

    name = "probe"
    version = "2.1.0"

    class Config(ConnectorConfig):
        behaviour: str = "ok"
        token: SecretStr = SecretStr("probe-secret-token")

    def __init__(self, config: Any = None, **kw: Any) -> None:
        super().__init__(config, **kw)
        self.setups = 0
        self.closes = 0

    async def setup(self) -> None:
        self.setups += 1

    async def close(self) -> None:
        self.closes += 1

    async def retrieve(self, queries: list[str], filters: Any, top_k: int, ctx: Any) -> list[Hit]:
        b = self.config.behaviour  # type: ignore[attr-defined]
        if b == "timeout":
            raise httpx.ConnectTimeout("slow upstream")
        if b == "refused":
            raise httpx.ConnectError("refused")
        if b == "503":
            raise httpx.HTTPStatusError("boom", request=httpx.Request("GET", "http://x"), response=httpx.Response(503))
        if b == "404":
            raise httpx.HTTPStatusError("gone", request=httpx.Request("GET", "http://x"), response=httpx.Response(404))
        if b == "429":
            raise httpx.HTTPStatusError("slow down", request=httpx.Request("GET", "http://x"), response=httpx.Response(429))
        if b == "bug":
            raise ValueError("a programming error")
        if b == "slow":
            await asyncio.sleep(30)
        return [Hit(chunk_id="c", document_id="d", text=" ".join(queries), score=1.0)]


def run(coro: Any) -> Any:
    return asyncio.run(coro)


class TestLifecycle:
    def test_setup_runs_once_before_first_use_whatever_happens(self) -> None:
        p = Probe()

        async def go() -> None:
            await p.retrieve(["a"], None, 1, None)
            await p.retrieve(["b"], None, 1, None)
            await p.setup()
            await p.setup()

        run(go())
        assert p.setups == 1

    def test_concurrent_first_calls_set_up_once(self) -> None:
        p = Probe()

        async def go() -> None:
            await asyncio.gather(*(p.retrieve(["a"], None, 1, None) for _ in range(5)))

        run(go())
        assert p.setups == 1

    def test_close_then_use_sets_up_again(self) -> None:
        p = Probe()

        async def go() -> None:
            await p.retrieve(["a"], None, 1, None)
            await p.close()
            await p.close()
            await p.retrieve(["a"], None, 1, None)

        run(go())
        assert (p.setups, p.closes) == (2, 2)

    def test_async_context_manager(self) -> None:
        async def go() -> Probe:
            async with Probe() as p:
                assert p.setups == 1
            return p

        assert run(go()).closes == 1

    def test_health_defaults_to_ok(self) -> None:
        assert run(Probe().health()).ok is True


class TestErrors:
    @pytest.mark.parametrize(
        ("behaviour", "retryable"),
        [("timeout", True), ("refused", True), ("503", True), ("429", True), ("404", False)],
    )
    def test_transport_failures_become_connector_errors(self, behaviour: str, retryable: bool) -> None:
        p = Probe(behaviour=behaviour)
        with pytest.raises(ConnectorError) as exc:
            run(p.retrieve(["a"], None, 1, None))
        assert exc.value.retryable is retryable
        assert exc.value.__cause__ is not None, "the original error stays attached"

    def test_programming_errors_are_never_swallowed_or_disguised(self) -> None:
        with pytest.raises(ValueError, match="a programming error"):
            run(Probe(behaviour="bug").retrieve(["a"], None, 1, None))

    def test_cancellation_is_not_translated(self) -> None:
        async def go() -> None:
            p = Probe(behaviour="slow")
            task = asyncio.ensure_future(p.retrieve(["a"], None, 1, None))
            await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            p.config.behaviour = "ok"  # type: ignore[attr-defined]
            assert await p.retrieve(["a"], None, 1, None)

        run(go())


class TestSpans:
    def test_one_span_per_call_with_identity_and_outcome(self) -> None:
        with capture_connector_spans() as exporter:
            run(Probe().retrieve(["a"], None, 1, None))
        (span,) = exporter.get_finished_spans()
        assert span.name == "atliq.connector retriever.probe"
        assert dict(span.attributes) == {
            "atliq.connector.kind": "retriever",
            "atliq.connector.name": "probe",
            "atliq.connector.version": "2.1.0",
            "atliq.connector.outcome": "ok",
        }

    def test_failures_are_marked_in_the_span(self) -> None:
        with capture_connector_spans() as exporter:
            with pytest.raises(ConnectorError):
                run(Probe(behaviour="timeout").retrieve(["a"], None, 1, None))
        (span,) = exporter.get_finished_spans()
        assert span.attributes["atliq.connector.outcome"] == "error"  # type: ignore[index]

    def test_secrets_never_reach_spans(self) -> None:
        with capture_connector_spans() as exporter:
            run(Probe().retrieve(["a"], None, 1, None))
        assert "probe-secret-token" not in str([dict(s.attributes) for s in exporter.get_finished_spans()])

    def test_async_generators_are_traced_for_their_whole_iteration(self) -> None:
        class Src(SourceConnector):
            name = "src"

            async def items(self) -> AsyncIterator[Document]:
                for i in range(3):
                    yield Document(id=str(i), content="x", title="t")

        with capture_connector_spans() as exporter:

            async def go() -> int:
                return len([d async for d in Src().items()])

            assert run(go()) == 3
        assert [s.name for s in exporter.get_finished_spans()] == ["atliq.connector source.src"]

    def test_toolkit_tools_listing_is_traced_and_does_not_start_a_loop_for_setup(self) -> None:
        class TK(Toolkit):
            name = "tk"
            setups = 0

            async def setup(self) -> None:
                type(self).setups += 1

            def tools(self) -> list[Any]:  # type: ignore[override]
                return [FunctionTool(lambda: None, name="noop", description="d")]

        with capture_connector_spans() as exporter:
            TK().tools()
        assert [s.name for s in exporter.get_finished_spans()] == ["atliq.connector toolkit.tk"]
        assert TK.setups == 0


class TestSyncWrappers:
    def test_async_methods_have_sync_twins(self) -> None:
        hits = Probe().retrieve_sync(["x"], None, 1, None)  # type: ignore[attr-defined]
        assert hits[0].text == "x"

    def test_async_generators_are_collected_into_lists(self) -> None:
        class Src(SourceConnector):
            name = "src"

            async def items(self) -> AsyncIterator[Document]:
                for i in range(2):
                    yield Document(id=str(i), content="x", title="t")

        assert [d.id for d in Src().items_sync()] == ["0", "1"]  # type: ignore[attr-defined]

    def test_sync_twin_works_inside_a_running_loop(self) -> None:
        async def go() -> Any:
            return Probe().retrieve_sync(["x"], None, 1, None)  # type: ignore[attr-defined]

        assert run(go())[0].text == "x"

    def test_unknown_attributes_still_raise(self) -> None:
        with pytest.raises(AttributeError):
            Probe().nonexistent_sync  # noqa: B018
        with pytest.raises(AttributeError):
            Probe().nonexistent  # noqa: B018

    def test_sync_errors_propagate(self) -> None:
        with pytest.raises(ConnectorError):
            Probe(behaviour="timeout").retrieve_sync(["a"], None, 1, None)  # type: ignore[attr-defined]


class TestIdentityAndConfig:
    def test_connector_name_overrides_name_for_registration(self) -> None:
        class Named(RetrieverConnector):
            connector_name = "registered-as"
            name = "instance-label"

            async def retrieve(self, queries: list[str], filters: Any, top_k: int, ctx: Any) -> list[Hit]:
                return []

        assert Named.identity() == "registered-as"
        with capture_connector_spans() as exporter:
            run(Named().retrieve([], None, 1, None))
        assert exporter.get_finished_spans()[0].name == "atliq.connector retriever.registered-as"

    def test_instances_can_carry_their_own_name(self) -> None:
        class Labelled(RetrieverConnector):
            connector_name = "labelled"

            def __init__(self, label: str) -> None:
                super().__init__()
                self.name = label

            async def retrieve(self, queries: list[str], filters: Any, top_k: int, ctx: Any) -> list[Hit]:
                return []

        assert Labelled("gpt-x").name == "gpt-x" and Labelled.identity() == "labelled"

    def test_unknown_config_fields_are_rejected(self) -> None:
        with pytest.raises(ValueError):
            Probe(bogus=1)

    def test_secrets_stay_out_of_repr(self) -> None:
        assert "probe-secret-token" not in repr(Probe())
        assert Probe().config.token.get_secret_value() == "probe-secret-token"  # type: ignore[attr-defined]

    def test_from_config_for_the_default_init_passes_the_config(self) -> None:
        cfg = Probe.Config(behaviour="ok")
        assert Probe.from_config(cfg).config is cfg

    def test_from_config_for_custom_signatures_passes_fields_as_keywords(self) -> None:
        class Custom(EmbedderConnector):
            name = "custom-embedder"

            class Config(ConnectorConfig):
                model: str = "m"
                dims: int = 3

            def __init__(self, model: str = "m", *, dims: int = 3) -> None:
                super().__init__(self.Config(model=model, dims=dims))
                self.dimensions = dims

            async def embed_passages(self, texts: list[str]) -> list[list[float]]:
                return [[0.0] * self.dimensions for _ in texts]

            async def embed_query(self, text: str) -> list[float]:
                return [0.0] * self.dimensions

        c = Custom.from_config(Custom.Config(model="bge", dims=5))
        assert (c.config.model, c.dimensions) == ("bge", 5)  # type: ignore[attr-defined]

    def test_from_config_refuses_to_drop_fields_silently(self) -> None:
        class Narrow(EmbedderConnector):
            name = "narrow"

            class Config(ConnectorConfig):
                dims: int = 3
                extra_option: str = "x"

            def __init__(self, dims: int = 3) -> None:
                super().__init__(self.Config(dims=dims))

            async def embed_passages(self, texts: list[str]) -> list[list[float]]:
                return []

            async def embed_query(self, text: str) -> list[float]:
                return []

        with pytest.raises(ConfigurationError, match="extra_option"):
            Narrow.from_config(Narrow.Config(dims=2, extra_option="y"))
        assert Narrow.from_config(Narrow.Config(dims=2)).config.dims == 2  # type: ignore[attr-defined]


def test_importing_connectors_makes_no_network_calls_and_loads_no_stage_modules() -> None:
    code = textwrap.dedent(
        """
        import socket, sys
        def boom(*a, **k):
            raise RuntimeError("network access at import time")
        socket.socket.connect = boom
        socket.create_connection = boom
        socket.getaddrinfo = boom
        import atliq.connectors, atliq.connectors.registry, atliq.connectors.kinds
        atliq.connectors.registry.list(load=False)
        assert "atliq.rag.stages" not in " ".join(sys.modules), [m for m in sys.modules if "stages" in m]
        assert "psycopg" not in sys.modules and "fastembed" not in sys.modules
        print("ok")
        """
    )
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"


def test_the_base_class_is_not_instantiable_as_a_kind() -> None:
    assert Connector.identity() == ""
