"""Render a complete agent project repository from a spec document.

``render_agent_project(spec, name, settings)`` is the single implementation behind AgentBuilder's Export
endpoint and ``atliq export agent`` / ``atliq init agent``. Rendering is deterministic: the same spec and
settings give the same bytes.

The project is thin code: ``agent.py`` loads ``spec/agent.yaml`` through ``Workflow.from_spec`` and binds the
tool implementations of ``tools.py``; guardrails, approval policy, budget and price table each have a small
module that is a customization point.
"""

from __future__ import annotations

import json
import pprint
import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlparse

import yaml

from atliq.agents.approvals import ApprovalPolicy
from atliq.agents.retry import RetryPolicy
from atliq.agents.spec import validate_spec
from atliq.agents.workflow.expressions import check_template, walk_templates
from atliq.errors import ConfigurationError
from atliq.export._files import ProjectFiles
from atliq.testing.paths import enumerate_paths, sample_input
from atliq.version import SPEC_VERSION, __version__

__all__ = ["render_agent_project", "sample_agent_spec"]

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
#: Secret names in templates are identifiers (``secrets.crm_token``): a hyphen would read as a subtraction.
_SECRET_REF = re.compile(r"\{\{\s*secrets\.([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")
#: Variables the platform injects into every project runner (model endpoint); they are not part of ``[runtime] env``.
PLATFORM_ENV = ("ATLIQ_MODEL_API_KEY", "ATLIQ_MODEL_BASE_URL")
TOOL_TYPES = ("rest", "mcp", "knowledge")


def sample_agent_spec() -> dict[str, Any]:
    """The example ``atliq init agent`` starts from: look up an order, ask the model, route, approve, refund."""
    return {
        "apiVersion": "atliq.agentbuilder/v1",
        "kind": "Agent",
        "metadata": {
            "id": "refund-helper",
            "name": "Refund helper",
            "description": "Checks an order and issues a refund, with approval above a limit.",
        },
        "spec": {
            "model": "default",
            "instructions": "You are a careful support assistant. Use only the information you are given.\n",
            "input_schema": {
                "type": "object",
                "required": ["order_id", "message"],
                "properties": {"order_id": {"type": "string"}, "message": {"type": "string"}},
            },
            "tools": ["lookup_order", "issue_refund"],
            "limits": {"max_steps": 25, "timeout_s": 300},
            "budget": {"max_total_tokens": 50000, "on_exceed": "raise"},
            "guardrails": {
                "input": [{"name": "pii", "config": {"action": "redact"}}],
                "output": [{"name": "pii", "config": {"action": "redact"}}],
            },
            "workflow": {
                "start": "lookup",
                "steps": [
                    {"id": "lookup", "type": "tool", "tool": "lookup_order", "args": {"order_id": "{{ input.order_id }}"}, "next": "classify"},
                    {
                        "id": "classify",
                        "type": "llm",
                        "prompt": "Does this message ask for a refund? Message: {{ input.message }}",
                        "output": {
                            "format": "json",
                            "schema": {"type": "object", "required": ["wants_refund"], "properties": {"wants_refund": {"type": "boolean"}}},
                        },
                        "next": "route",
                    },
                    {
                        "id": "route",
                        "type": "branch",
                        "cases": [{"when": "{{ not steps.classify.output.wants_refund }}", "next": "done_no"}],
                        "default": "approve",
                    },
                    {
                        "id": "approve",
                        "type": "approval",
                        "title": "Approve refund",
                        "summary": "Refund {{ steps.lookup.output.total }} on order {{ input.order_id }}",
                        "payload": {"amount": "{{ steps.lookup.output.total }}"},
                        "editable": ["amount"],
                        "policy": {
                            "rules": [
                                {
                                    "when": "{{ payload.amount > 5000 }}",
                                    "require": {"roles": ["finance_lead"], "count": 1, "separation_of_duties": True, "expires_in_s": 86400},
                                }
                            ],
                            "default": "allow",
                        },
                        "on_reject": "done_rejected",
                        "next": "refund",
                    },
                    {
                        "id": "refund",
                        "type": "tool",
                        "tool": "issue_refund",
                        "args": {"order_id": "{{ input.order_id }}", "amount": "{{ steps.approve.output.payload.amount }}"},
                        "next": "done_ok",
                    },
                    {"id": "done_ok", "type": "end", "output": {"status": "refunded", "refund": "{{ steps.refund.output }}"}},
                    {"id": "done_rejected", "type": "end", "output": {"status": "rejected"}},
                    {"id": "done_no", "type": "end", "output": {"status": "no_refund_requested"}},
                ],
            },
        },
    }


def _literal(value: Any) -> str:
    return pprint.pformat(value, sort_dicts=True, width=100)


def _package_name(slug: str) -> str:
    pkg = re.sub(r"[^a-z0-9_]", "_", slug.lower())
    return pkg if re.match(r"^[a-z_]", pkg) else "agent_" + pkg


def _ui(spec: Mapping[str, Any]) -> dict[str, Any]:
    """What the spec says, gathered once for the templates."""
    body = spec["spec"]
    plain_tools = [t for t in body.get("tools", []) if isinstance(t, str) and not t.startswith("mcp://")]
    opaque = [t for t in body.get("tools", []) if not (isinstance(t, str) and not t.startswith("mcp://"))]
    aliases = {body.get("model", "default")}
    for step in body["workflow"]["steps"]:
        if step.get("model"):
            aliases.add(step["model"])
    env_refs = sorted({m for _, text in walk_templates({"x": body}) for m in _ENV_REF.findall(text)} | set(_env_refs(body)))
    toolkits = sorted({t["toolkit"] for t in opaque if isinstance(t, dict)})
    mcp = [t for t in opaque if isinstance(t, str)]
    return {
        "plain_tools": plain_tools,
        "opaque": bool(opaque),
        "aliases": sorted(aliases),
        "env_refs": env_refs,
        "toolkits": toolkits,
        "mcp": mcp,
        "windows": bool((body.get("budget") or {}).get("windows")),
        "has_budget_cost": (body.get("budget") or {}).get("max_cost") is not None,
    }


def _env_refs(value: Any) -> list[str]:
    out: list[str] = []
    if isinstance(value, str):
        out += _ENV_REF.findall(value)
    elif isinstance(value, Mapping):
        for v in value.values():
            out += _env_refs(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            out += _env_refs(v)
    return out


def _secret_env(name: str) -> str:
    """The environment variable a secret becomes: ``crm-token`` -> ``CRM_TOKEN``."""
    return re.sub(r"[^A-Z0-9_]", "_", name.upper())


def _tool_defs(settings: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for tname, raw in (settings.get("tools") or {}).items():
        d = dict(raw)
        d.setdefault("type", "rest")
        if d["type"] not in TOOL_TYPES:
            raise ConfigurationError(f"tool '{tname}': type must be one of {', '.join(TOOL_TYPES)}, got {d['type']!r}", "INVALID_TOOL_SETTINGS")
        out[tname] = d
    return out


def _referenced_tools(plain_tools: list[str], defs: Mapping[str, dict[str, Any]]) -> list[tuple[str, dict[str, Any] | None]]:
    """The registry tools a spec uses, once each and in order. ``crm.search`` names a tool of the ``mcp`` registry
    tool ``crm``; a name without a definition is a plain REST tool of the default tools service."""
    out: list[tuple[str, dict[str, Any] | None]] = []
    for tname in plain_tools:
        head = tname.split(".", 1)[0]
        reg = tname if tname in defs else head if "." in tname and defs.get(head, {}).get("type") == "mcp" else tname
        if all(reg != seen for seen, _ in out):
            out.append((reg, defs.get(reg)))
    return out


def _secrets_used(tools: list[tuple[str, dict[str, Any] | None]]) -> list[str]:
    names: set[str] = set()
    for _, d in tools:
        if d is None:
            continue
        names.update(_SECRET_REF.findall(json.dumps(d, default=str)))
        if d.get("api_key_secret"):
            names.add(str(d["api_key_secret"]))
    return sorted(names)


def _hostport(url: str) -> str | None:
    """``host:port`` of an absolute URL, or ``None`` for a relative or templated one."""
    if "{{" in url.split("://", 1)[-1].split("/", 1)[0]:
        return None
    parsed = urlparse(url if "://" in url else "http://" + url)
    if not parsed.hostname:
        return None
    return f"{parsed.hostname}:{parsed.port or (443 if parsed.scheme in ('https', 'mcps') else 80)}"


def _check_tool_settings(tname: str, d: Mapping[str, Any]) -> None:
    """Fail at export time, not at the first run, when a tool's retry or approval settings do not parse."""
    try:
        if d.get("retry"):
            RetryPolicy.from_dict(dict(d["retry"]))
        if d.get("approval"):
            ApprovalPolicy.from_spec(dict(d["approval"]))
            for rule in dict(d["approval"]).get("rules") or []:
                check_template(str(rule.get("when", "")))
    except Exception as exc:
        raise ConfigurationError(f"tool '{tname}': invalid settings: {exc}", "INVALID_TOOL_SETTINGS") from exc
    if d["type"] == "mcp" and not d.get("discovered") and not d.get("tool"):
        raise ConfigurationError(
            f"tool '{tname}' is an MCP tool with no discovered tools: refresh it on the platform before exporting", "MCP_TOOLS_UNKNOWN"
        )
    if d["type"] == "knowledge":
        for key in ("base_url", "collection"):
            if not d.get(key):
                raise ConfigurationError(f"tool '{tname}': a knowledge tool needs '{key}'", "INVALID_TOOL_SETTINGS")


def render_agent_project(
    spec: Mapping[str, Any], name: str | None = None, settings: Mapping[str, Any] | None = None
) -> ProjectFiles:
    """Render the agent project for ``spec``.

    ``settings`` (all optional): ``sdk_version``, ``python`` (``">=3.10"``), ``memory_mb``, ``timeout_s``,
    ``egress`` (host:port list), ``prices`` (``{model alias: [input_per_million, output_per_million, currency]}``)
    and ``connector_packages`` (``{package: version}`` for custom connectors the spec names), plus what the
    platform knows about the spec's tools, models and runs:

    ``tools``
        ``{tool name: definition}`` for the registry tools the spec uses. ``type`` is ``rest`` (default),
        ``mcp`` or ``knowledge``; all types take the registry options ``side_effects``, ``idempotent``,
        ``timeout_s``, ``retry`` (``{max_attempts, backoff_s, retry_on}``), ``approval`` (an approval policy as in a
        spec) and ``forward_principal``. ``rest``: ``method``, ``url`` (a template; without it ``path`` is relative
        to ``TOOLS_URL``), ``headers``, ``query``, ``body``, ``response_path``, ``description`` and
        ``input_schema``; ``mcp``: ``url``, ``headers``, ``tool`` (wrap that one MCP tool under the registry
        name) and ``discovered`` (the server's tools, ``[{name, description, inputSchema}]``, needed unless
        ``tool`` is set; they are exposed as ``<name>.<tool>``); ``knowledge``: ``base_url``, ``api_key_secret``,
        ``collection``, ``top_k``, ``filters``. Without a definition a tool is ``POST {TOOLS_URL}/<name>``.
        A ``{{ secrets.name }}`` template becomes the environment variable ``NAME``; secret values are never
        written to the project.
    ``models``
        ``{alias: {base_url, model, supports_json_schema}}``: defaults for ``settings.py``; the environment
        variables ``ATLIQ_MODEL_BASE_URL``, ``ATLIQ_MODEL_API_KEY`` and ``ATLIQ_MODEL_<ALIAS>`` override them.
    ``run_samples``
        Inputs of recent successful runs (at most 20, no outputs) added to ``tests/evals/dataset.jsonl``.
    """
    settings = dict(settings or {})
    report = validate_spec(spec)
    if not report.ok:
        report.raise_if_invalid()
    doc = _normalize(spec)
    slug = doc["metadata"]["id"]
    project_name = name or slug
    pkg = _package_name(project_name)
    ui = _ui(doc)
    sdk_version = str(settings.get("sdk_version", __version__))
    description = doc["metadata"].get("description", "") or doc["metadata"]["name"]
    paths = enumerate_paths(doc)

    defs = _tool_defs(settings)
    tools = _referenced_tools(ui["plain_tools"], defs)
    for tname, d in tools:
        if d is not None:
            _check_tool_settings(tname, d)
    secret_env = {n: _secret_env(n) for n in _secrets_used(tools)}
    forwards = any(d is not None and d.get("forward_principal") for _, d in tools)
    uses_tools_url = any(d is None or (d["type"] == "rest" and not d.get("url")) for _, d in tools)
    has_knowledge = any(d is not None and d["type"] == "knowledge" for _, d in tools)
    models = {a: dict((settings.get("models") or {}).get(a) or {}) for a in ui["aliases"]}

    manifest_env = sorted(
        {*(["TOOLS_URL"] if uses_tools_url else []), *ui["env_refs"], *secret_env.values(),
         *(["LEDGER_DSN"] if ui["windows"] else []), *(["PRINCIPAL_SIGNING_KEY"] if forwards else [])}
    )
    env_names = sorted({*PLATFORM_ENV, *manifest_env})
    egress = list(settings.get("egress") or [])
    for url in ui["mcp"]:
        hostport = re.sub(r"^[a-z]+://", "", url).split("/")[0]
        egress.append(hostport)
    for _, d in tools:
        if d is None:
            continue
        for key in ("url", "base_url"):
            if d.get(key) and (hp := _hostport(str(d[key]))):
                egress.append(hp)
    extras = sorted({*(["rag"] if "knowledge" in ui["toolkits"] or has_knowledge else []), *(["postgres"] if ui["windows"] else [])})
    sdk_dep = f"atliq-sdk[{','.join(extras)}]=={sdk_version}" if extras else f"atliq-sdk=={sdk_version}"
    deps = [sdk_dep] + [f"{p}=={v}" for p, v in sorted((settings.get("connector_packages") or {}).items())]

    files = ProjectFiles()
    files.add("atliq.toml", _atliq_toml(project_name, pkg, description, settings, sorted(set(egress)), manifest_env))
    files.add("pyproject.toml", _pyproject(project_name, pkg, description, settings, deps))
    files.add("requirements.lock", _lock(deps))
    files.add(f"src/{pkg}/__init__.py", f'"""{doc["metadata"]["name"]}: an Atliq agent project."""\n')
    files.add(f"src/{pkg}/agent.py", _agent_py(pkg))
    files.add(f"src/{pkg}/tools.py", _tools_py(tools, ui, secret_env))
    files.add(f"src/{pkg}/guardrails.py", _GUARDRAILS_PY)
    files.add(f"src/{pkg}/policies.py", _POLICIES_PY)
    files.add(f"src/{pkg}/budgets.py", _budgets_py(ui, settings))
    files.add(f"src/{pkg}/settings.py", _settings_py(ui, models, secret_env))
    files.add("spec/agent.yaml", yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=100, default_flow_style=False))
    files.add("tests/__init__.py", "")
    if forwards:
        files.add("tests/conftest.py", _CONFTEST_PY)
    files.add("tests/test_agent.py", _test_agent_py(pkg, ui))
    files.add("tests/evals/__init__.py", "")
    sample = sample_input(doc)
    files.add("tests/evals/dataset.jsonl", _dataset(sample, settings.get("run_samples") or []))
    files.add("tests/evals/test_evals.py", _test_evals_py(pkg, ui))
    files.add("Dockerfile", _dockerfile())
    files.add("compose.yml", _compose(project_name, pkg))
    files.add(".env.example", _env_example(env_names))
    files.add("Makefile", _makefile(pkg))
    files.add("README.md", _readme(doc, project_name, pkg, ui, len(paths), env_names, uses_tools_url))
    files.add(".github/workflows/ci.yml", _ci())
    files.add(".gitignore", ".venv/\n__pycache__/\n*.pyc\n.env\n.pytest_cache/\nledger.db\n")
    return files


def _normalize(spec: Mapping[str, Any]) -> dict[str, Any]:
    """A plain, JSON-like deep copy (so rendering never depends on the caller's object types)."""
    import json

    out: dict[str, Any] = json.loads(json.dumps(spec))
    return out


# --------------------------------------------------------------------------------------------- files


def _atliq_toml(name: str, pkg: str, description: str, settings: Mapping[str, Any], egress: list[str], env: list[str]) -> str:
    def arr(items: list[str]) -> str:
        return "[" + ", ".join(f'"{i}"' for i in items) + "]"

    esc = description.replace("\\", "\\\\").replace('"', '\\"')
    return (
        "[project]\n"
        'kind = "agent"\n'
        f'name = "{name}"\n'
        f'entrypoint = "{pkg}.agent:agent"\n'
        f'description = "{esc}"\n\n'
        "[sdk]\n"
        f'version = "{SPEC_VERSION}"\n\n'
        "[runtime]\n"
        f'python = "{settings.get("python", ">=3.10")}"\n'
        f"memory_mb = {int(settings.get('memory_mb', 256))}\n"
        f"timeout_s = {int(settings.get('timeout_s', 600))}\n"
        f"egress = {arr(egress)}\n"
        f"env = {arr(env)}\n"
    )


def _pyproject(name: str, pkg: str, description: str, settings: Mapping[str, Any], deps: list[str]) -> str:
    dep_lines = ",\n".join(f'  "{d}"' for d in deps)
    esc = description.replace("\\", "\\\\").replace('"', '\\"')
    return f'''[build-system]
requires = ["hatchling>=1.25"]
build-backend = "hatchling.build"

[project]
name = "{name}"
version = "0.1.0"
description = "{esc}"
requires-python = "{settings.get("python", ">=3.10")}"
dependencies = [
{dep_lines},
]

[project.optional-dependencies]
dev = ["pytest>=8", "pytest-asyncio>=0.23"]

[tool.hatch.build.targets.wheel]
packages = ["src/{pkg}"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
asyncio_default_fixture_loop_scope = "function"
testpaths = ["tests"]
pythonpath = ["src"]
'''


def _lock(deps: list[str]) -> str:
    pins = "\n".join(d for d in deps)
    return (
        "# Pins for this project. This file is a starting point: run `make lock` to regenerate it fully pinned and\n"
        "# hashed with uv (needs network access) before deploying.\n" + pins + "\n"
    )


def _agent_py(pkg: str) -> str:
    return '''"""Builds the agent from ``spec/agent.yaml``.

The spec is the source of truth for the workflow. To customise behaviour, edit the spec, or change the small
modules this file wires in: ``tools.py`` (tool implementations), ``guardrails.py``, ``policies.py`` and
``budgets.py`` (each defaults to what the spec says).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from atliq.agents.workflow import Workflow

from . import budgets, guardrails, policies, settings, tools

SPEC_PATH = Path(__file__).resolve().parents[2] / "spec" / "agent.yaml"


def load_spec() -> dict[str, Any]:
    """The spec document this project was exported from."""
    loaded: dict[str, Any] = yaml.safe_load(SPEC_PATH.read_text(encoding="utf-8"))
    return loaded


def build() -> Workflow:
    """A fresh workflow (tests build one per run so nothing leaks between them)."""
    cfg = settings.load()
    doc = load_spec()
    registry = settings.build_registry(cfg)
    budget, ledgers = budgets.build_budget(doc, cfg)
    return Workflow.from_spec(
        doc,
        tools=tools.build_tools(cfg),
        registry=registry,
        price_table=budgets.build_prices(registry),
        guardrails=guardrails.build_guardrails(doc),
        approvals=policies.build_policy(doc),
        budget=budget,
        ledgers=ledgers,
        principal_signer=settings.build_principal_signer(cfg),
    )


#: The entrypoint named in ``atliq.toml``.
agent = build()
'''


_GUARDRAILS_PY = '''"""Guardrail configuration. Defaults to the guardrails named in ``spec/agent.yaml``."""

from __future__ import annotations

from typing import Any

from atliq.agents.workflow import guardrails_from_spec
from atliq.guardrails import Guardrails


def build_guardrails(doc: dict[str, Any]) -> Guardrails | None:
    """Return the guardrails to use. Replace this with code to add custom guardrails
    (``@atliq.guardrails.guardrail``); code-native guardrails cannot be written back to the spec."""
    return guardrails_from_spec(doc["spec"].get("guardrails"))
'''

_POLICIES_PY = '''"""Approval policy. Defaults to the policy in ``spec/agent.yaml`` (``spec.approvals.policy``)."""

from __future__ import annotations

from typing import Any

from atliq.agents import ApprovalPolicy
from atliq.agents.workflow import approvals_from_spec


def build_policy(doc: dict[str, Any]) -> ApprovalPolicy | None:
    """The agent-level policy for tool calls made by ``agent`` steps. Build one in code with
    ``atliq.agents.approvals`` predicates (``Tool``, ``Arg``, ``Ctx``) if the spec cannot express it."""
    return approvals_from_spec(doc["spec"].get("approvals"))
'''


def _budgets_py(ui: Mapping[str, Any], settings: Mapping[str, Any]) -> str:
    prices = {alias: list((settings.get("prices") or {}).get(alias, (0.0, 0.0, "USD"))) for alias in ui["aliases"]}
    return f'''"""Budget and price table.

``PRICES`` maps each model alias to ``(input_per_million, output_per_million, currency)``. The defaults are
placeholders (zero): set your gateway's real prices, otherwise ``max_cost`` budgets never trip. Costs are looked up by
the model name a call used, so ``build_prices`` also prices the name each alias resolves to now (an environment
override such as ``ATLIQ_MODEL_DEFAULT`` changes it) with the alias's price.
"""

from __future__ import annotations

from typing import Any

from atliq.agents import Budget, LedgerBudget
from atliq.agents.models import PriceTable
from atliq.agents.workflow import budget_from_spec

from .settings import Settings

PRICES = PriceTable(
    {{k: (float(v[0]), float(v[1]), str(v[2])) for k, v in {_literal(prices)}.items()}}
)


def build_prices(registry: Any) -> PriceTable:
    """``PRICES`` plus an entry for the model name each alias of ``registry`` resolves to."""
    table = PriceTable(PRICES.to_dict())
    for alias in registry.aliases():
        entry = PRICES.to_dict().get(alias)
        name = getattr(registry.resolve(alias), "name", None)
        if entry is not None and name and not table.known(name):
            table.set(name, *entry)
    return table


def build_ledger(cfg: Settings) -> Any:
    """The shared ledger for ``spec.budget.windows`` (Postgres when ``LEDGER_DSN`` is set, else SQLite)."""
    if cfg.ledger_dsn:
        from atliq.agents.budgets import PostgresBudgetLedger

        return PostgresBudgetLedger(cfg.ledger_dsn)
    from atliq.agents.budgets import SQLiteBudgetLedger

    return SQLiteBudgetLedger("ledger.db")


def build_budget(doc: dict[str, Any], cfg: Settings) -> tuple[Budget | None, list[LedgerBudget]]:
    section = doc["spec"].get("budget")
    ledger = build_ledger(cfg) if section and section.get("windows") else None
    return budget_from_spec(section, ledger)
'''


def _settings_py(ui: Mapping[str, Any], models: Mapping[str, Mapping[str, Any]], secret_env: Mapping[str, str]) -> str:
    defaults = {
        alias: {k: m[k] for k in ("base_url", "model", "supports_json_schema") if m.get(k) is not None}
        for alias, m in models.items()
    }
    return f'''"""Environment-driven settings. Nothing here makes a network call.

Model endpoint: ``ATLIQ_MODEL_BASE_URL`` and ``ATLIQ_MODEL_API_KEY`` (AgentBuilder sets both for deployed projects);
``ATLIQ_MODEL_<ALIAS>`` overrides the model name of one alias. ``MODELS`` holds the defaults the project was exported
with (no keys).
"""

from __future__ import annotations

import base64
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from atliq.agents import PrincipalSigner
from atliq.agents.models import ModelRegistry, OpenAICompatible

#: The model aliases the spec uses, with the endpoint and model name each was exported with.
MODELS: dict[str, dict[str, object]] = {_literal(defaults)}

#: Secret name -> the environment variable that holds its value.
SECRET_ENV: dict[str, str] = {_literal(dict(secret_env))}


def alias_env(alias: str) -> str:
    return "ATLIQ_MODEL_" + re.sub(r"[^A-Z0-9_]", "_", alias.upper())


@dataclass(frozen=True)
class Settings:
    model_base_url: str | None
    model_api_key: str
    tools_url: str
    ledger_dsn: str | None
    principal_signing_key: str | None = None
    secrets: dict[str, str] = field(default_factory=dict)
    model_names: dict[str, str] = field(default_factory=dict)

    def tool_url(self, path: str) -> str:
        return self.tools_url.rstrip("/") + "/" + path.lstrip("/")


def load(env: Mapping[str, str] | None = None) -> Settings:
    e = os.environ if env is None else env
    return Settings(
        model_base_url=e.get("ATLIQ_MODEL_BASE_URL") or None,
        model_api_key=e.get("ATLIQ_MODEL_API_KEY", ""),
        tools_url=e.get("TOOLS_URL", "http://localhost:8810"),
        ledger_dsn=e.get("LEDGER_DSN") or None,
        principal_signing_key=e.get("PRINCIPAL_SIGNING_KEY") or None,
        secrets={{name: e[var] for name, var in SECRET_ENV.items() if e.get(var)}},
        model_names={{alias: e[alias_env(alias)] for alias in MODELS if e.get(alias_env(alias))}},
    )


def build_registry(cfg: Settings) -> ModelRegistry:
    models = {{}}
    for alias, defaults in MODELS.items():
        models[alias] = OpenAICompatible(
            base_url=cfg.model_base_url or str(defaults.get("base_url") or "http://localhost:4000/v1"),
            api_key=cfg.model_api_key or None,
            model=cfg.model_names.get(alias) or str(defaults.get("model") or alias),
            supports_native_output=bool(defaults.get("supports_json_schema", True)),
        )
    return ModelRegistry(models)


def build_principal_signer(cfg: Settings) -> PrincipalSigner | None:
    """Signs the principal sent to tools marked ``forward_principal`` (``PRINCIPAL_SIGNING_KEY``, base64)."""
    if not cfg.principal_signing_key:
        return None
    return PrincipalSigner(base64.b64decode(cfg.principal_signing_key))
'''


def _common_options(d: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    if d.get("timeout_s") is not None:
        out.append(f"timeout_s={float(d['timeout_s'])!r}")
    if d.get("side_effects"):
        out.append(f"side_effects={d['side_effects']!r}")
    if d.get("idempotent") is not None:
        out.append(f"idempotent={bool(d['idempotent'])!r}")
    if d.get("retry"):
        out.append(f"retry=RetryPolicy.from_dict({_literal(dict(d['retry']))})")
    if d.get("approval"):
        out.append(f"requires_approval=ApprovalPolicy.from_spec({_literal(dict(d['approval']))})")
    if d.get("forward_principal"):
        out.append("forward_principal=True")
    return out


def _rest_entry(tname: str, d: Mapping[str, Any] | None) -> str:
    d = d or {}
    method = str(d.get("method", "POST")).upper()
    url = repr(str(d["url"])) if d.get("url") else f"cfg.tool_url({d.get('path', tname)!r})"
    schema = d.get("input_schema") or d.get("params_schema") or {"type": "object", "properties": {}, "additionalProperties": True}
    lines = [f"    out[{tname!r}] = RestTool(", f"        {tname!r},", f"        {method!r},", f"        {url},", f"        params_schema={_literal(schema)},"]
    for key in ("headers", "query", "body"):
        if d.get(key) is not None:
            lines.append(f"        {key}={_literal(d[key])},")
    if d.get("response_path"):
        lines.append(f"        response_path={str(d['response_path'])!r},")
    lines.append(f"        description={str(d.get('description', ''))!r},")
    lines += [f"        {opt}," for opt in _common_options(d)]
    if _SECRET_REF.search(json.dumps(d, default=str)):
        lines.append("        secrets=cfg.secrets,")
    lines.append("    )")
    return "\n".join(lines)


def _mcp_entry(tname: str, d: Mapping[str, Any]) -> str:
    var = "mcp_" + re.sub(r"[^a-z0-9_]", "_", tname.lower())
    headers = _literal(dict(d.get("headers") or {}))
    opts = "".join(f", {opt}" for opt in _common_options(d))
    lines = [f"    {var} = McpClient({str(d['url'])!r}, headers=_with_secrets({headers}, cfg.secrets))"]
    discovered = list(d.get("discovered") or [])
    if d.get("tool"):
        remote = str(d["tool"])
        definition = next(
            (x for x in discovered if x.get("name") == remote),
            {"name": remote, "description": d.get("description", ""), "inputSchema": d.get("input_schema") or {"type": "object", "properties": {}}},
        )
        lines += [
            f"    tool = McpTool({var}, {remote!r}, {_literal(definition)}{opts})",
            f"    tool.name = {tname!r}  # the registry name",
            "    out[tool.name] = tool",
        ]
    else:
        lines += [
            f"    for definition in {_literal(discovered)}:",
            f"        tool = McpTool({var}, definition[\"name\"], definition, prefix={tname + '.'!r}{opts})",
            "        out[tool.name] = tool",
        ]
    return "\n".join(lines)


def _knowledge_entry(tname: str, d: Mapping[str, Any]) -> str:
    secret = d.get("api_key_secret")
    key = f"cfg.secrets.get({str(secret)!r}, \"\")" if secret else '""'
    lines = [
        f"    rag = RagClient(base_url={str(d['base_url'])!r}, api_key={key})",
        f"    out[{tname!r}] = KnowledgeTool(",
        f"        rag.pipeline({str(d['collection'])!r}),",
        f"        top_k={int(d.get('top_k') or 5)},",
        f"        name={tname!r},",
    ]
    if d.get("description"):
        lines.append(f"        description={str(d['description'])!r},")
    if d.get("filters"):
        lines.append(f"        filters={_literal(dict(d['filters']))},")
    if d.get("timeout_s") is not None:
        lines.append(f"        timeout_s={float(d['timeout_s'])!r},")
    lines.append("    )")
    return "\n".join(lines)


def _tools_py(tools: list[tuple[str, dict[str, Any] | None]], ui: Mapping[str, Any], secret_env: Mapping[str, str]) -> str:
    kinds = {(d["type"] if d else "rest") for _, d in tools}
    uses = {opt for _, d in tools if d for opt in (d.get("retry") and "retry", d.get("approval") and "approval") if opt}
    imports = ["from atliq.agents.rest import RestTool", "from atliq.agents.tools import Tool"]
    if "retry" in uses:
        imports.insert(0, "from atliq.agents import RetryPolicy")
    if "approval" in uses:
        imports.insert(0, "from atliq.agents import ApprovalPolicy")
    if "mcp" in kinds:
        imports.append("from atliq.agents.mcp import McpClient, McpTool")
    if "knowledge" in kinds:
        imports += ["from atliq.agents.knowledge import KnowledgeTool", "from atliq.rag.client import Client as RagClient"]
    helper = (
        '''

_SECRET = re.compile(r"\\{\\{\\s*secrets\\.([A-Za-z0-9_.-]+)\\s*\\}\\}")


def _with_secrets(headers: dict[str, str], secrets: dict[str, str]) -> dict[str, str]:
    """Fill ``{{ secrets.name }}`` in header values from the environment (a missing secret becomes empty)."""
    return {k: _SECRET.sub(lambda m: secrets.get(m.group(1), ""), v) for k, v in headers.items()}
'''
        if "mcp" in kinds
        else ""
    )
    if "mcp" in kinds:
        imports.insert(0, "import re")
    entries: list[str] = []
    for tname, d in tools:
        kind = d["type"] if d else "rest"
        entries.append(_rest_entry(tname, d) if kind == "rest" else _mcp_entry(tname, d or {}) if kind == "mcp" else _knowledge_entry(tname, d or {}))
    body = "\n".join(entries) if entries else "    # this spec uses no named tools"
    secret_note = (
        "\nSecrets referenced by the tools are read from the environment: "
        + ", ".join(f"``{var}`` ({name})" for name, var in sorted(secret_env.items()))
        + ".\n"
        if secret_env
        else ""
    )
    import_block = "\n".join(imports)
    return f'''"""Tool implementations, bound by name to the tools listed in ``spec/agent.yaml``.

A tool without a definition is a REST call to ``TOOLS_URL`` (``POST /<tool name>``) carrying the idempotency key,
run and trace headers. Replace an entry with a Python function decorated with ``@atliq.agents.tool`` when the
logic lives in this project, or point it at another endpoint.
{secret_note}"""

from __future__ import annotations

{import_block}

from .settings import Settings
{helper}

def build_tools(cfg: Settings) -> dict[str, Tool]:
    out: dict[str, Tool] = {{}}
{body}
    return out
'''


_CONFTEST_PY = '''"""Offline test setup: tools that forward the caller's principal need a signing key to build the workflow."""

import base64
import os

os.environ.setdefault("PRINCIPAL_SIGNING_KEY", base64.b64encode(b"test-only-signing-key-0123456789ab").decode())
'''


def _test_agent_py(pkg: str, ui: Mapping[str, Any]) -> str:
    skip = (
        "\n\npytestmark = pytest.mark.skip(reason=\"this spec uses MCP or toolkit tools, which are discovered over the network\")\n"
        if ui["opaque"]
        else ""
    )
    return f'''"""One test per path through the workflow, run offline with a mock model and scripted tools."""

from __future__ import annotations

import pytest
from atliq.agents import Principal
from atliq.agents.spec import validate_spec
from atliq.testing.paths import enumerate_paths, executed_steps, run_path

from {pkg}.agent import build, load_spec

SPEC = load_spec()
PATHS = enumerate_paths(SPEC)
{skip}

def test_spec_is_valid() -> None:
    assert validate_spec(SPEC).ok


def test_spec_round_trips() -> None:
    wf = build()
    steps = wf.to_spec()["spec"]["workflow"]["steps"]
    assert [(s["id"], s["type"]) for s in steps] == [(s["id"], s["type"]) for s in SPEC["spec"]["workflow"]["steps"]]
    assert wf.to_spec()["spec"]["workflow"]["start"] == SPEC["spec"]["workflow"]["start"]


@pytest.mark.parametrize("path", PATHS, ids=[p.id for p in PATHS])
async def test_workflow_path(path) -> None:  # type: ignore[no-untyped-def]
    result = await run_path(build(), path, spec=SPEC, principal=Principal("tester", ["care"]))
    assert result.status == "completed"
    assert executed_steps(result) == path.steps
'''


def _dataset(sample: Any, run_samples: list[Any]) -> str:
    """The smoke case plus the inputs of recent runs (at most 20, no outputs: they are for ``atliq eval``)."""
    rows: list[dict[str, Any]] = [{"id": "smoke-1", "input": sample, "tags": ["smoke"]}]
    seen = {json.dumps(sample, sort_keys=True)}
    for item in run_samples[:20]:
        key = json.dumps(item, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"id": f"run-{len(rows)}", "input": item, "tags": ["run-sample"]})
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)


def _test_evals_py(pkg: str, ui: Mapping[str, Any]) -> str:
    skip = (
        "\n\npytestmark = pytest.mark.skip(reason=\"this spec uses MCP or toolkit tools, which are discovered over the network\")\n"
        if ui["opaque"]
        else ""
    )
    return f'''"""Runs the ``smoke`` case of tests/evals/dataset.jsonl with EvalRunner, driven by a mock model.
The other cases (inputs of recent runs, when the project was exported with them) are for ``atliq eval`` against your real
model: add expected outputs to them there."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from atliq.testing import Dataset, EvalRunner
from atliq.testing.evaluators import CaseOutcome, EvaluatorResult
from atliq.testing.paths import enumerate_paths, scripted_overrides

from {pkg}.agent import build, load_spec

SPEC = load_spec()
{skip}

class Completed:
    """Passes when the run finished."""

    name = "completed"

    async def evaluate(self, case: Any, outcome: CaseOutcome) -> EvaluatorResult:
        ok = outcome.result is not None and outcome.result.status == "completed"
        return EvaluatorResult(self.name, ok, 1.0 if ok else 0.0, "" if ok else str(outcome.error or "did not complete"))


async def test_dataset_smoke() -> None:
    dataset = Dataset.from_jsonl(Path(__file__).with_name("dataset.jsonl")).filter("smoke")
    workflow = build()
    with workflow.override(**scripted_overrides(SPEC, enumerate_paths(SPEC)[0])):
        report = await EvalRunner(workflow, dataset, [Completed()], concurrency=1).run()
    assert report.total == len(dataset) and report.pass_rate == 1.0, report.to_json()
'''


def _dockerfile() -> str:
    return """FROM python:3.12-slim
WORKDIR /app
COPY requirements.lock pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.lock
COPY atliq.toml ./
COPY spec ./spec
COPY src ./src
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
# The runner speaks newline-delimited JSON on stdin/stdout, one request per process (see the SDK docs).
CMD ["python", "-m", "atliq.runner", "--manifest", "atliq.toml"]
"""


def _compose(name: str, pkg: str) -> str:
    return f"""services:
  agent:
    build: .
    image: {name}:local
    env_file: .env
    stdin_open: true   # `docker compose run --rm -i agent` and send a `run` message, or use `make run`
"""


def _env_example(env: list[str]) -> str:
    lines = ["# Copy to .env. The names marked (platform) are set by AgentBuilder for deployed projects; the others are",
             "# also listed in atliq.toml ([runtime] env). Secret values are never exported."]
    defaults = {"ATLIQ_MODEL_BASE_URL": "http://localhost:4000/v1", "TOOLS_URL": "http://localhost:8810"}
    for n in env:
        lines.append(f"{n}={defaults.get(n, '')}" + ("  # (platform)" if n in PLATFORM_ENV else ""))
    return "\n".join(lines) + "\n"


def _makefile(pkg: str) -> str:
    return f""".PHONY: install lock test validate run eval docker

PY ?= python

install:
\t$(PY) -m pip install -r requirements.lock
\t$(PY) -m pip install -e ".[dev]"

lock:
\tuv pip compile pyproject.toml --generate-hashes -o requirements.lock

test:
\t$(PY) -m pytest

validate:
\tatliq spec validate spec/agent.yaml

run:
\tPYTHONPATH=src atliq run {pkg}.agent:agent --input '$(INPUT)'

eval:
\tPYTHONPATH=src atliq eval tests/evals/dataset.jsonl --target {pkg}.agent:agent

docker:
\tdocker compose build
"""


def _ci() -> str:
    return """name: ci
on: [push, pull_request]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: python -m pip install -r requirements.lock
      - run: python -m pip install -e ".[dev]"
      - run: python -m pytest
"""


def _readme(doc: Mapping[str, Any], name: str, pkg: str, ui: Mapping[str, Any], n_paths: int, env: list[str], uses_tools_url: bool) -> str:
    meta = doc["metadata"]
    tools = ", ".join(f"`{t}`" for t in ui["plain_tools"]) or "none"
    tools_note = "REST calls to `TOOLS_URL` by default." if uses_tools_url else "As configured on the platform."
    env_list = "\n".join(f"- `{n}`" for n in env)
    return f"""# {meta["name"]}

{meta.get("description", "")}

This project was rendered by `atliq-sdk` {__version__} from the agent spec `{meta["id"]}`. It runs the same
engine as Atliq AgentBuilder, so a run here behaves like a run on the platform (same steps, tool calls,
approvals and output).

## Layout

| Path | What it is |
|---|---|
| `spec/agent.yaml` | The workflow, guardrails, budget and approval policy. The source of truth. |
| `src/{pkg}/agent.py` | Loads the spec with `Workflow.from_spec`; the entrypoint is `{pkg}.agent:agent`. |
| `src/{pkg}/tools.py` | Tool implementations ({tools}). {tools_note} |
| `src/{pkg}/guardrails.py`, `policies.py`, `budgets.py` | Customisation points; each defaults to the spec. |
| `src/{pkg}/settings.py` | Environment-driven settings and the model registry. |
| `tests/test_agent.py` | One test per workflow path ({n_paths}), offline with a mock model. |
| `tests/evals/` | A sample dataset and the test that runs it with `EvalRunner`. |
| `atliq.toml` | The project manifest read by `atliq deploy` and the runner. |

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
make install
make test
export ATLIQ_MODEL_BASE_URL=http://localhost:4000/v1 ATLIQ_MODEL_API_KEY=...
make run INPUT='{{"order_id": "O-1042", "message": "I want a refund"}}'
```

Configuration comes from environment variables (see `.env.example`):

{env_list}

`budgets.py` ships placeholder zero prices for the models in the spec: set your gateway's prices there,
otherwise a `max_cost` budget never trips.

## Deploy

```bash
make lock          # fully pinned, hashed requirements.lock (needs network access)
atliq deploy . --wait
```

`requirements.lock` in the export is a short starting point, not a resolved lock: run `make lock` first.

## Approvals

A run that needs approval returns `status="awaiting_approval"` with the pending requests and its state; resume it
with `agent.resume(state, decisions=[...])`, in this process or another one.
"""
