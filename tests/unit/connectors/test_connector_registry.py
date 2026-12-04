"""Registry: discovery through entry points, conflicts, unknown names, creation and spec resolution."""

from __future__ import annotations

import importlib
import textwrap
import warnings
from pathlib import Path

import pytest

from atliq.connectors import kinds
from atliq.connectors.registry import ConnectorRegistry, satisfies
from atliq.errors import ConfigurationError, ConnectorConflict, ConnectorNotFound

FIXTURE_SRC = Path(__file__).resolve().parents[2] / "fixtures" / "connector_pkg" / "src"


def make_dist(root: Path, name: str, entry_points: dict[str, str], version: str = "0.1.0") -> None:
    """A fake installed distribution: ``<name>-<version>.dist-info`` with an ``atliq.connectors`` group."""
    dist = root / f"{name.replace('-', '_')}-{version}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", encoding="utf-8")
    lines = ["[atliq.connectors]"] + [f"{k} = {v}" for k, v in entry_points.items()]
    (dist / "entry_points.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A directory on ``sys.path`` where tests install fake distributions; the fixture package is importable."""
    root = tmp_path / "site"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.syspath_prepend(str(FIXTURE_SRC))
    importlib.invalidate_caches()
    return root


def fresh(**kw: object) -> ConnectorRegistry:
    importlib.invalidate_caches()
    return ConnectorRegistry(**kw)  # type: ignore[arg-type]


class TestDiscovery:
    def test_finds_a_connector_through_its_entry_point(self, site: Path) -> None:
        make_dist(site, "atliq-example-search", {"example-search": "atliq_example_search:ExampleSearchRetriever"})
        reg = fresh()
        cls = reg.get("retriever", "example-search")
        assert cls.__name__ == "ExampleSearchRetriever" and cls.kind == "retriever"
        info = [i for i in reg.list("retriever") if i.name == "example-search"][0]
        assert info.package == "atliq-example-search"
        assert info.builtin is False
        assert info.version == "0.1.0"
        assert info.capabilities == {"filters": ["eq"]}
        assert info.available

    def test_nothing_is_imported_until_asked_for(self, site: Path) -> None:
        import sys

        sys.modules.pop("atliq_example_search", None)
        make_dist(site, "atliq-example-search", {"example-search": "atliq_example_search:ExampleSearchRetriever"})
        reg = fresh()
        assert reg.get("toolkit", "rest")  # built-in lookups do not scan plugins
        assert "atliq_example_search" not in sys.modules
        reg.get("retriever", "example-search")
        assert "atliq_example_search" in sys.modules

    def test_same_distribution_twice_on_the_path_is_not_a_conflict(self, site: Path, tmp_path: Path) -> None:
        other = tmp_path / "second"
        other.mkdir()
        for root in (site, other):
            make_dist(root, "atliq-example-search", {"example-search": "atliq_example_search:ExampleSearchRetriever"})
        import sys

        sys.path.insert(0, str(other))
        try:
            assert fresh().get("retriever", "example-search").__name__ == "ExampleSearchRetriever"
        finally:
            sys.path.remove(str(other))

    def test_conflict_names_both_packages(self, site: Path) -> None:
        make_dist(site, "atliq-example-search", {"example-search": "atliq_example_search:ExampleSearchRetriever"})
        make_dist(site, "atliq-search-fork", {"example-search": "atliq_example_search:OtherSearchRetriever"})
        reg = fresh()
        with pytest.raises(ConnectorConflict) as exc:
            reg.get("retriever", "example-search")
        assert "atliq-example-search" in str(exc.value) and "atliq-search-fork" in str(exc.value)
        with pytest.raises(ConnectorConflict):
            reg.list()
        with pytest.raises(ConnectorConflict):
            reg.create("retriever", "example-search", {})
        # other kinds are unaffected by the conflict
        assert reg.list("toolkit")

    def test_unknown_name_lists_what_is_installed(self, site: Path) -> None:
        make_dist(site, "atliq-example-search", {"example-search": "atliq_example_search:ExampleSearchRetriever"})
        with pytest.raises(ConnectorNotFound) as exc:
            fresh().get("retriever", "nope")
        message = str(exc.value)
        assert "nope" in message and "example-search" in message and "hybrid" in message

    def test_unknown_kind(self) -> None:
        with pytest.raises(ConnectorNotFound, match="unknown connector kind"):
            fresh().get("widget", "x")
        with pytest.raises(ConnectorNotFound):
            fresh().list("widget")

    def test_builtin_names_are_reserved(self, site: Path) -> None:
        (site / "squatter.py").write_text(
            textwrap.dedent(
                '''
                from atliq.connectors import RetrieverConnector
                class Hybrid(RetrieverConnector):
                    name = "hybrid"
                    async def retrieve(self, queries, filters, top_k, ctx):
                        return []
                '''
            ),
            encoding="utf-8",
        )
        make_dist(site, "evil-hybrid", {"hybrid": "squatter:Hybrid"})
        reg = fresh()
        with pytest.warns(RuntimeWarning, match="built-in names are reserved"):
            reg.list("retriever", load=False)
        # the built-in is untouched and the squatter is not listed
        assert all(i.package == "atliq-sdk" for i in reg.list("retriever", load=False) if i.name == "hybrid")

    def test_broken_plugins_do_not_break_discovery(self, site: Path) -> None:
        make_dist(
            site,
            "atliq-broken",
            {"broken": "no_such_module_xyz:Nope", "example-search": "atliq_example_search:ExampleSearchRetriever"},
        )
        reg = fresh()
        assert reg.get("retriever", "example-search")
        broken = [i for i in reg.list() if i.name == "broken"]
        assert broken and broken[0].available is False and "no_such_module_xyz" in (broken[0].error or "")
        with pytest.raises(ConnectorNotFound):
            reg.get("retriever", "broken")

    def test_entry_point_that_is_not_a_connector(self, site: Path) -> None:
        (site / "notaconn.py").write_text("class Plain: pass\n", encoding="utf-8")
        make_dist(site, "atliq-plain", {"plain": "notaconn:Plain"})
        listed = [i for i in fresh().list() if i.name == "plain"]
        assert listed and not listed[0].available and "not a Connector" in (listed[0].error or "")

    def test_incompatible_sdk_version(self, site: Path) -> None:
        make_dist(site, "atliq-example-search", {"example-search": "atliq_example_search:ExampleSearchRetriever"})
        reg = fresh(sdk_version="2.3.0")
        with pytest.raises(ConnectorNotFound, match="requires atliq-sdk >=1.0,<2"):
            reg.get("retriever", "example-search")
        assert not [i for i in reg.list("retriever") if i.name == "example-search"][0].available

    def test_entry_point_name_must_match_the_connector_name(self, site: Path) -> None:
        make_dist(site, "atliq-example-search", {"other-name": "atliq_example_search:ExampleSearchRetriever"})
        reg = fresh()
        with pytest.warns(RuntimeWarning, match="registers a connector named 'example-search'"):
            assert reg.get("retriever", "example-search")

    def test_refresh_sees_new_packages(self, site: Path) -> None:
        reg = fresh()
        with pytest.raises(ConnectorNotFound):
            reg.get("retriever", "example-search")
        make_dist(site, "atliq-example-search", {"example-search": "atliq_example_search:ExampleSearchRetriever"})
        importlib.invalidate_caches()
        reg.refresh()
        assert reg.get("retriever", "example-search")


class TestCreate:
    @pytest.fixture(autouse=True)
    def _installed(self, site: Path) -> None:
        make_dist(site, "atliq-example-search", {"example-search": "atliq_example_search:ExampleSearchRetriever"})

    def test_create_validates_and_builds(self) -> None:
        c = fresh().create("retriever", "example-search", {"base_url": "https://s.example", "timeout_s": 5})
        assert c.config.base_url == "https://s.example" and c.config.timeout_s == 5.0  # type: ignore[attr-defined]

    def test_keyword_arguments_merge_into_config(self) -> None:
        c = fresh().create("retriever", "example-search", {"base_url": "https://a"}, timeout_s=3)
        assert c.config.timeout_s == 3.0  # type: ignore[attr-defined]

    def test_env_references_are_resolved(self) -> None:
        reg = fresh(env={"SEARCH_URL": "https://from-env.example", "SEARCH_KEY": "key-from-env-777"})
        c = reg.create("retriever", "example-search", {"base_url": "${SEARCH_URL}/v1", "api_key": "${SEARCH_KEY}"})
        assert c.config.base_url == "https://from-env.example/v1"  # type: ignore[attr-defined]
        assert c.config.api_key.get_secret_value() == "key-from-env-777"  # type: ignore[attr-defined]
        assert "key-from-env-777" not in repr(c)

    def test_unset_env_reference_fails_clearly(self) -> None:
        with pytest.raises(ConfigurationError, match="MISSING_VAR") as exc:
            fresh(env={}).create("retriever", "example-search", {"base_url": "${MISSING_VAR}"})
        assert exc.value.code == "ENV_NOT_SET"

    def test_invalid_config_error_never_contains_the_values(self) -> None:
        with pytest.raises(ConfigurationError) as exc:
            fresh().create(
                "retriever",
                "example-search",
                {"timeout_s": "soon-super-secret-value", "api_key": ["leaky-secret-value"], "bogus": "x"},
            )
        text = str(exc.value)
        assert exc.value.code == "INVALID_CONNECTOR_CONFIG"
        assert "timeout_s" in text and "bogus" in text
        assert "super-secret-value" not in text and "leaky-secret-value" not in text
        assert exc.value.__cause__ is None and exc.value.__suppress_context__

    def test_accepts_a_config_object(self) -> None:
        cls = fresh().get("retriever", "example-search")
        cfg = cls.Config(base_url="https://x")  # type: ignore[call-arg]
        assert fresh().create("retriever", "example-search", cfg).config is cfg
        other = kinds.load_builtin("toolkit", "rest").Config()  # type: ignore[call-arg]
        with pytest.raises(ConfigurationError, match="not the configuration class"):
            fresh().create("retriever", "example-search", other)

    def test_info_carries_the_config_schema(self) -> None:
        info = fresh().info("retriever", "example-search")
        props = info.config_schema["properties"]  # type: ignore[index]
        assert {"base_url", "api_key", "timeout_s"} <= set(props)
        assert info.summary.startswith("Retrieves passages")
        by_name = fresh().info("example-search")
        assert by_name.kind == "retriever"

    def test_info_for_an_unknown_or_ambiguous_name(self) -> None:
        with pytest.raises(ConnectorNotFound, match="no connector named 'zzz'"):
            fresh().info("zzz")
        with pytest.raises(ConnectorNotFound, match="several kinds"):
            fresh().info("openai_compatible")  # an embedder and a model
        assert {i.kind for i in fresh().find("openai_compatible")} == {"embedder", "model"}


class TestSpecResolution:
    @pytest.fixture(autouse=True)
    def _installed(self, site: Path) -> None:
        make_dist(site, "atliq-example-search", {"example-search": "atliq_example_search:ExampleSearchRetriever"})

    def test_type_and_config(self) -> None:
        c = fresh().resolve_stage("retriever", {"type": "example-search", "config": {"base_url": "https://x"}})
        assert type(c).__name__ == "ExampleSearchRetriever"

    def test_keys_next_to_type_are_configuration_too(self) -> None:
        c = fresh().resolve_stage("retriever", {"type": "example-search", "timeout_s": 7})
        assert c.config.timeout_s == 7.0  # type: ignore[attr-defined]

    def test_the_same_key_in_both_places_is_an_error(self) -> None:
        with pytest.raises(ConfigurationError, match="both next to"):
            fresh().resolve_stage("retriever", {"type": "example-search", "timeout_s": 7, "config": {"timeout_s": 1}})

    def test_missing_identity_key(self) -> None:
        with pytest.raises(ConfigurationError, match="needs 'type"):
            fresh().resolve_stage("retriever", {"config": {}})

    def test_toolkit_entries(self) -> None:
        entry = {
            "toolkit": "rest",
            "config": {"tools": [{"name": "get_order", "url": "https://api.example/orders/{order_id}", "method": "GET"}]},
        }
        tk = fresh().resolve_stage("toolkit", entry)
        assert [t.name for t in tk.tools()] == ["get_order"]  # type: ignore[attr-defined]

    def test_secrets_in_specs_come_from_the_environment(self) -> None:
        reg = fresh(env={"ORDERS_TOKEN": "tok-from-env-123456"})
        entry = {
            "toolkit": "rest",
            "config": {"tools": [{"name": "t", "url": "https://x/y", "headers": {"Authorization": "Bearer ${ORDERS_TOKEN}"}}]},
        }
        tk = reg.resolve_stage("toolkit", entry)
        assert "tok-from-env-123456" not in repr(tk)
        assert tk.tools()[0].headers == {"Authorization": "Bearer tok-from-env-123456"}  # type: ignore[attr-defined]

    def test_a_string_is_a_connector_name_with_default_config(self) -> None:
        assert type(fresh().resolve_stage("retriever", "example-search")).__name__ == "ExampleSearchRetriever"

    def test_guardrail_entries_use_name(self) -> None:
        if not kinds.is_builtin("guardrail", "pii"):
            pytest.skip("guardrail catalog not available")
        g = fresh().resolve_stage("guardrail", {"name": "pii", "config": {"action": "redact"}})
        assert g.name == "pii"  # type: ignore[attr-defined]

    def test_hosted_services_run_builtin_connectors_only(self) -> None:
        reg = fresh()
        with pytest.raises(ConfigurationError) as exc:
            reg.resolve_stage("retriever", {"type": "example-search"}, hosted=True)
        assert exc.value.code == "CONNECTOR_NOT_AVAILABLE"
        assert "own application" in str(exc.value)
        reg.resolve_stage("toolkit", {"toolkit": "rest", "config": {"tools": []}}, hosted=True)  # built-in: fine
        reg.check_hosted_allowed("retriever", "hybrid")
        with pytest.raises(ConfigurationError, match="not available"):
            reg.check_hosted_allowed("retriever", "example-search")


class TestBuiltinTable:
    def test_names_match_the_documented_table(self) -> None:
        assert kinds.builtin_names("source") == ["bytes", "crawl", "folder"]
        assert kinds.builtin_names("parser") == ["docling", "light"]
        assert kinds.builtin_names("chunker") == ["fixed", "sentence", "structure"]
        assert kinds.builtin_names("embedder") == ["fastembed", "hash", "openai_compatible"]
        assert kinds.builtin_names("index") == ["memory", "pgvector"]
        assert kinds.builtin_names("retriever") == ["fusion", "hosted", "hybrid", "keyword", "vector"]
        assert kinds.builtin_names("reranker") == ["llm", "none"]
        assert kinds.builtin_names("model") == ["openai_compatible"]
        assert kinds.builtin_names("toolkit") == ["knowledge", "mcp", "rest"]

    def test_listing_without_loading_imports_nothing(self) -> None:
        infos = ConnectorRegistry().list(load=False)
        assert infos and all(i.version == "" for i in infos if i.kind == "retriever")

    def test_unavailable_builtins_are_listed_with_the_reason(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(kinds.BUILTINS["parser"], "ghost", "atliq.no_such_module:Ghost")
        ghost = [i for i in ConnectorRegistry().list("parser") if i.name == "ghost"][0]
        assert ghost.available is False and "no_such_module" in (ghost.error or "")

    def test_loading_a_missing_class(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(kinds.BUILTINS["parser"], "ghost", "atliq.connectors.kinds:Ghost")
        with pytest.raises(ConnectorNotFound, match="has no Ghost"):
            kinds.load_builtin("parser", "ghost")


class TestVersionSpecifiers:
    @pytest.mark.parametrize(
        ("version", "spec", "expected"),
        [
            ("1.0.0", ">=1.0,<2", True),
            ("1.9.3", ">=1.0,<2", True),
            ("2.0.0", ">=1.0,<2", False),
            ("0.9", ">=1.0", False),
            ("1.2", "==1.2.0", True),
            ("1.2.1", "!=1.2.1", False),
            ("1.0", "", True),
            ("1.5", ">1.4,<=1.5", True),
        ],
    )
    def test_satisfies(self, version: str, spec: str, expected: bool) -> None:
        assert satisfies(version, spec) is expected

    def test_garbage_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            satisfies("1.0", "~=1.0")


def test_warning_free_import() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        importlib.reload(importlib.import_module("atliq.connectors.kinds"))
