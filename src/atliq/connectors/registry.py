"""Connector registry: discovery by name, creation from configuration, spec resolution.

Packages register connectors through the Python entry-point group ``atliq.connectors``::

    [project.entry-points."atliq.connectors"]
    example-search = "atliq_example_search:ExampleSearchRetriever"

Discovery is lazy: nothing is imported until a connector is asked for (built-ins by their reserved names are
loaded from :mod:`atliq.connectors.kinds` without touching the entry points at all).

Rules:

* **Built-in names are reserved.** A package that registers a built-in kind and name is ignored with a
  ``RuntimeWarning``; the built-in wins.
* Two installed packages registering the same kind and name raise :class:`ConnectorConflict` naming both.
* An unknown name raises :class:`ConnectorNotFound` listing what is installed for that kind.
* Configuration is validated against the connector's ``Config``; ``${NAME}`` references are resolved from the
  environment first. Error messages never contain the offending values, so secrets do not leak.
"""

from __future__ import annotations

import builtins
import importlib.metadata
import re
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field
from pydantic import ValidationError as PydanticValidationError

from atliq.connectors import kinds
from atliq.connectors.base import Connector
from atliq.connectors.config import ConnectorConfig, resolve_env
from atliq.errors import ConfigurationError, ConnectorConflict, ConnectorNotFound
from atliq.version import __version__

__all__ = [
    "ENTRY_POINT_GROUP",
    "ConnectorInfo",
    "ConnectorRegistry",
    "check_hosted_allowed",
    "create",
    "default_registry",
    "find",
    "get",
    "info",
    "list",
    "refresh",
    "resolve_stage",
    "satisfies",
]

ENTRY_POINT_GROUP = "atliq.connectors"
SDK_PACKAGE = "atliq-sdk"


class ConnectorInfo(BaseModel):
    """What the registry knows about one connector."""

    kind: str
    name: str
    version: str = ""
    sdk_compat: str = ""
    package: str = SDK_PACKAGE
    builtin: bool = True
    target: str = ""
    summary: str = ""
    capabilities: dict[str, Any] = Field(default_factory=dict)
    config_schema: dict[str, Any] | None = None
    available: bool = True
    error: str | None = None


# --------------------------------------------------------------------------- version specifiers

_CLAUSE = re.compile(r"^(>=|<=|==|!=|>|<)\s*(\d+(?:\.\d+)*)")


def _vtuple(text: str) -> tuple[int, ...]:
    m = re.match(r"\d+(?:\.\d+)*", text.strip())
    if not m:
        raise ValueError(f"not a version: {text!r}")
    return tuple(int(p) for p in m.group().split("."))


def satisfies(version: str, spec: str) -> bool:
    """Whether ``version`` satisfies a comma separated specifier such as ``">=1.0,<2"``."""
    have = _vtuple(version)
    for raw in spec.split(","):
        clause = raw.strip()
        if not clause:
            continue
        m = _CLAUSE.match(clause)
        if not m:
            raise ValueError(f"unsupported version specifier clause {clause!r}")
        op, want_text = m.groups()
        want = _vtuple(want_text)
        n = max(len(have), len(want))
        a = have + (0,) * (n - len(have))
        b = want + (0,) * (n - len(want))
        ok = {">=": a >= b, "<=": a <= b, "==": a == b, "!=": a != b, ">": a > b, "<": a < b}[op]
        if not ok:
            return False
    return True


# --------------------------------------------------------------------------- discovery


@dataclass
class _Entry:
    kind: str
    name: str
    package: str
    target: str
    cls: type[Connector] | None = None
    error: str | None = None


@dataclass
class _Discovery:
    entries: builtins.list[_Entry] = field(default_factory=builtins.list)
    by_key: dict[tuple[str, str], builtins.list[_Entry]] = field(default_factory=dict)


def _default_entry_points(group: str) -> Iterable[importlib.metadata.EntryPoint]:
    eps = importlib.metadata.entry_points()
    if hasattr(eps, "select"):
        return eps.select(group=group)
    return eps.get(group, [])  # pragma: no cover - Python < 3.10


def _dist_name(ep: importlib.metadata.EntryPoint) -> str:
    dist = getattr(ep, "dist", None)
    if dist is not None:
        try:
            return str(dist.metadata["Name"])
        except Exception:  # pragma: no cover - broken metadata
            return "unknown"
    return "unknown"  # pragma: no cover


class ConnectorRegistry:
    """Discovers and creates connectors. ``entry_points`` can be injected (tests); by default the installed
    distributions are scanned once and cached until :meth:`refresh`."""

    def __init__(
        self,
        entry_points: Callable[[], Iterable[importlib.metadata.EntryPoint]] | None = None,
        *,
        group: str = ENTRY_POINT_GROUP,
        sdk_version: str = __version__,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self._entry_points = entry_points or (lambda: _default_entry_points(group))
        self._sdk_version = sdk_version
        self._env = env
        self._discovery: _Discovery | None = None

    def refresh(self) -> None:
        """Forget what was discovered (after installing a package, or in tests)."""
        self._discovery = None

    # -- discovery -------------------------------------------------------------------------------

    def _discover(self) -> _Discovery:
        if self._discovery is not None:
            return self._discovery
        found = _Discovery()
        seen: set[tuple[str, str]] = set()  # (package, target): the same distribution can appear twice on a path
        for ep in self._entry_points():
            package = _dist_name(ep)
            marker = (package, ep.value)
            if marker in seen:
                continue
            seen.add(marker)
            entry = self._load_entry(ep, package)
            if entry.cls is not None and kinds.is_builtin(entry.kind, entry.name):
                warnings.warn(
                    f"package {package} tries to register the built-in {entry.kind} connector "
                    f"'{entry.name}'; built-in names are reserved, so it is ignored",
                    RuntimeWarning,
                    stacklevel=2,
                )
                continue
            found.entries.append(entry)
            if entry.cls is not None:
                found.by_key.setdefault((entry.kind, entry.name), []).append(entry)
        self._discovery = found
        return found

    def _load_entry(self, ep: importlib.metadata.EntryPoint, package: str) -> _Entry:
        entry = _Entry(kind="", name=ep.name, package=package, target=ep.value)
        try:
            cls = ep.load()
        except Exception as exc:  # a broken plugin must not break discovery of the others
            entry.error = f"cannot import {ep.value}: {type(exc).__name__}: {exc}"
            return entry
        if not (isinstance(cls, type) and issubclass(cls, Connector)):
            entry.error = f"{ep.value} is not a Connector subclass"
            return entry
        entry.kind = cls.kind
        entry.name = cls.identity() or ep.name
        if cls.kind not in kinds.KINDS:
            entry.error = f"{ep.value} has unknown kind {cls.kind!r}"
            return entry
        if entry.name != ep.name:
            warnings.warn(
                f"entry point '{ep.name}' of {package} registers a connector named '{entry.name}'; "
                f"it is registered as '{entry.name}'",
                RuntimeWarning,
                stacklevel=2,
            )
        try:
            if not satisfies(self._sdk_version, cls.sdk_compat):
                entry.error = f"requires atliq-sdk {cls.sdk_compat}, installed {self._sdk_version}"
        except ValueError as exc:
            entry.error = f"invalid sdk_compat {cls.sdk_compat!r}: {exc}"
        entry.cls = cls
        return entry

    def _conflict(self, kind: str, name: str, entries: builtins.list[_Entry]) -> ConnectorConflict:
        who = " and ".join(f"{e.package} ({e.target})" for e in entries)
        return ConnectorConflict(f"{kind} connector '{name}' is registered by both {who}")

    def _external(self, kind: str, name: str) -> _Entry | None:
        found = self._discover().by_key.get((kind, name))
        if not found:
            return None
        if len(found) > 1:
            raise self._conflict(kind, name, found)
        return found[0]

    # -- lookup ----------------------------------------------------------------------------------

    def installed_names(self, kind: str) -> builtins.list[str]:
        """Names of every connector of ``kind``: built-in and installed."""
        names = set(kinds.builtin_names(kind))
        names.update(n for (k, n) in self._discover().by_key if k == kind)
        return sorted(names)

    def get(self, kind: str, name: str) -> type[Connector]:
        """The class registered as ``kind`` / ``name``."""
        if kind not in kinds.KINDS:
            raise ConnectorNotFound(f"unknown connector kind '{kind}'; kinds: {', '.join(kinds.KINDS)}")
        if kinds.is_builtin(kind, name):
            return kinds.load_builtin(kind, name)
        entry = self._external(kind, name)
        if entry is None or entry.cls is None:
            raise ConnectorNotFound(
                f"no {kind} connector named '{name}'; installed {kind} connectors: "
                + (", ".join(self.installed_names(kind)) or "(none)")
            )
        if entry.error:
            raise ConnectorNotFound(f"{kind} connector '{name}' ({entry.package}) is not usable: {entry.error}")
        return entry.cls

    def create(
        self, kind: str, name: str, config: Mapping[str, Any] | ConnectorConfig | None = None, **kwargs: Any
    ) -> Connector:
        """Create a connector from configuration, validated against its ``Config``.

        ``${NAME}`` in string values is replaced by the environment variable ``NAME``. Invalid configuration
        raises ``ConfigurationError`` (code ``INVALID_CONNECTOR_CONFIG``) whose message names the fields but
        never shows their values.
        """
        cls = self.get(kind, name)
        if isinstance(config, ConnectorConfig):
            if not isinstance(config, cls.Config):
                raise ConfigurationError(
                    f"{type(config).__name__} is not the configuration class of {kind} connector '{name}'",
                    "INVALID_CONNECTOR_CONFIG",
                )
            return cls.from_config(config)
        data = resolve_env({**(config or {}), **kwargs}, self._env)
        try:
            cfg = cls.Config(**data)
        except PydanticValidationError as exc:
            problems = "; ".join(
                (".".join(str(p) for p in e["loc"]) or "<config>") + ": " + e["msg"] for e in exc.errors()
            )
            raise ConfigurationError(
                f"invalid configuration for {kind} connector '{name}': {problems}", "INVALID_CONNECTOR_CONFIG"
            ) from None
        return cls.from_config(cfg)

    # -- information -----------------------------------------------------------------------------

    @staticmethod
    def _jsonable(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): ConnectorRegistry._jsonable(v) for k, v in value.items()}
        if isinstance(value, (set, frozenset)):
            return sorted((ConnectorRegistry._jsonable(v) for v in value), key=str)
        if isinstance(value, (builtins.list, tuple)):
            return [ConnectorRegistry._jsonable(v) for v in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    def _info_of(
        self, cls: type[Connector], *, builtin: bool, package: str, target: str, name: str, schema: bool
    ) -> ConnectorInfo:
        doc = (cls.__doc__ or "").strip().splitlines()
        config_schema: dict[str, Any] | None = None
        if schema:
            try:
                config_schema = cls.Config.model_json_schema()
            except Exception as exc:  # a Config with exotic field types
                config_schema = {"error": f"cannot build a JSON schema: {exc}"}
        return ConnectorInfo(
            kind=cls.kind,
            name=name,
            version=cls.version,
            sdk_compat=cls.sdk_compat,
            package=package,
            builtin=builtin,
            target=target,
            summary=doc[0].strip() if doc else "",
            capabilities=self._jsonable(cls.capabilities),
            config_schema=config_schema,
        )

    def _info_for(self, kind: str, name: str, *, schema: bool, load: bool = True) -> ConnectorInfo:
        if kinds.is_builtin(kind, name):
            target = kinds.builtin_target(kind, name)
            if not load:
                return ConnectorInfo(kind=kind, name=name, target=target)
            try:
                cls = kinds.load_builtin(kind, name)
            except Exception as exc:  # optional dependency missing, class not written yet
                return ConnectorInfo(kind=kind, name=name, target=target, available=False, error=str(exc))
            return self._info_of(cls, builtin=True, package=SDK_PACKAGE, target=target, name=name, schema=schema)
        entry = self._external(kind, name)
        if entry is None or entry.cls is None:
            raise ConnectorNotFound(
                f"no {kind} connector named '{name}'; installed {kind} connectors: "
                + (", ".join(self.installed_names(kind)) or "(none)")
            )
        info = self._info_of(
            entry.cls, builtin=False, package=entry.package, target=entry.target, name=name, schema=schema
        )
        if entry.error:
            info.available = False
            info.error = entry.error
        return info

    def list(self, kind: str | None = None, *, load: bool = True, schema: bool = False) -> builtins.list[ConnectorInfo]:
        """Every known connector (built-in and installed), optionally of one ``kind``.

        With ``load=False`` built-ins are listed without importing their classes (no version or summary).
        Broken plugins are listed with ``available=False`` and an ``error``.
        """
        if kind is not None and kind not in kinds.KINDS:
            raise ConnectorNotFound(f"unknown connector kind '{kind}'; kinds: {', '.join(kinds.KINDS)}")
        out: builtins.list[ConnectorInfo] = []
        for k in (kind,) if kind else kinds.KINDS:
            for name in kinds.builtin_names(k):
                out.append(self._info_for(k, name, schema=schema, load=load))
        disc = self._discover()
        for (k, name), entries in sorted(disc.by_key.items()):
            if kind is not None and k != kind:
                continue
            if len(entries) > 1:
                raise self._conflict(k, name, entries)
            out.append(self._info_for(k, name, schema=schema))
        for entry in disc.entries:  # plugins that did not load
            if entry.cls is None and (kind is None or entry.kind in ("", kind)):
                out.append(
                    ConnectorInfo(
                        kind=entry.kind,
                        name=entry.name,
                        package=entry.package,
                        builtin=False,
                        target=entry.target,
                        available=False,
                        error=entry.error,
                    )
                )
        return sorted(out, key=lambda i: (i.kind, i.name))

    def find(self, name: str) -> builtins.list[ConnectorInfo]:
        """Every connector called ``name``, across kinds (with the Config schema)."""
        out: builtins.list[ConnectorInfo] = []
        for k in kinds.KINDS:
            if name in self.installed_names(k):
                out.append(self._info_for(k, name, schema=True))
        return out

    def info(self, name_or_kind: str, name: str | None = None) -> ConnectorInfo:
        """Identity and Config JSON schema of one connector: ``info("retriever", "hybrid")`` or, when the
        name is unique across kinds, ``info("hybrid")``."""
        if name is not None:
            if name_or_kind not in kinds.KINDS:
                raise ConnectorNotFound(f"unknown connector kind '{name_or_kind}'; kinds: {', '.join(kinds.KINDS)}")
            return self._info_for(name_or_kind, name, schema=True)
        matches = self.find(name_or_kind)
        if not matches:
            known = sorted({n for k in kinds.KINDS for n in self.installed_names(k)})
            raise ConnectorNotFound(f"no connector named '{name_or_kind}'; installed: {', '.join(known) or '(none)'}")
        if len(matches) > 1:
            where = ", ".join(m.kind for m in matches)
            raise ConnectorNotFound(f"'{name_or_kind}' exists for several kinds ({where}); pass the kind")
        return matches[0]

    # -- specs -----------------------------------------------------------------------------------

    def resolve_stage(self, kind: str, entry: Mapping[str, Any] | str, *, hosted: bool = False) -> Connector:
        """Create the connector a spec entry names.

        * RAG stages: ``{type: <name>, config: {...}}`` (extra keys next to ``type`` are configuration too,
          as in ``{type: hybrid, top_k: 8}``).
        * Toolkits: ``{toolkit: <name>, config: {...}}``.
        * Guardrails: ``{name: <name>, config: {...}}``.

        With ``hosted=True`` only built-in connectors are allowed (:meth:`check_hosted_allowed`).
        """
        if isinstance(entry, str):
            name, config = entry, {}
        else:
            raw = dict(entry)
            order = {"toolkit": ("toolkit", "type", "name"), "guardrail": ("name", "type", "toolkit")}.get(
                kind, ("type", "toolkit", "name")
            )
            key = next((k for k in order if k in raw), None)
            if key is None:
                raise ConfigurationError(
                    f"a {kind} entry needs '{order[0]}: <connector name>'", "INVALID_CONNECTOR_CONFIG"
                )
            name = str(raw.pop(key))
            config = dict(raw.pop("config", None) or {})
            for k, v in raw.items():
                if k in config:
                    raise ConfigurationError(
                        f"'{k}' is given both next to '{key}' and inside 'config' for {kind} '{name}'",
                        "INVALID_CONNECTOR_CONFIG",
                    )
                config[k] = v
        if hosted:
            self.check_hosted_allowed(kind, name)
        return self.create(kind, name, config)

    @staticmethod
    def check_hosted_allowed(kind: str, name: str) -> None:
        """Hosted Enterprise RAG and AgentBuilder spec agents run built-in connectors only.

        Raises ``ConfigurationError`` with code ``CONNECTOR_NOT_AVAILABLE`` for anything else.
        """
        if not kinds.is_builtin(kind, name):
            raise ConfigurationError(
                f"{kind} connector '{name}' is not available on hosted services: they run built-in "
                "connectors only. Run it in your own application, an exported project or a code project.",
                "CONNECTOR_NOT_AVAILABLE",
            )


# --------------------------------------------------------------------------- module level API

_default: ConnectorRegistry | None = None


def default_registry() -> ConnectorRegistry:
    """The process-wide registry (created on first use; holds only the discovery cache)."""
    global _default
    if _default is None:
        _default = ConnectorRegistry()
    return _default


def refresh() -> None:
    """Drop the discovery cache of the default registry."""
    default_registry().refresh()


def list(kind: str | None = None, *, load: bool = True, schema: bool = False) -> builtins.list[ConnectorInfo]:
    return default_registry().list(kind, load=load, schema=schema)


def get(kind: str, name: str) -> type[Connector]:
    return default_registry().get(kind, name)


def create(kind: str, name: str, config: Mapping[str, Any] | ConnectorConfig | None = None, **kwargs: Any) -> Connector:
    return default_registry().create(kind, name, config, **kwargs)


def info(name_or_kind: str, name: str | None = None) -> ConnectorInfo:
    return default_registry().info(name_or_kind, name)


def find(name: str) -> builtins.list[ConnectorInfo]:
    return default_registry().find(name)


def resolve_stage(kind: str, entry: Mapping[str, Any] | str, *, hosted: bool = False) -> Connector:
    return default_registry().resolve_stage(kind, entry, hosted=hosted)


def check_hosted_allowed(kind: str, name: str) -> None:
    ConnectorRegistry.check_hosted_allowed(kind, name)
