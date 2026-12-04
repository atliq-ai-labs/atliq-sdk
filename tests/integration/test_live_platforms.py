"""Live integration tests: both quickstarts, export of an agent and a pipeline, a code project
deploy and run, and an approval decided through the SDK.

They run against live containers and skip unless configured:

    ATLIQ_RAG_URL, ATLIQ_RAG_KEY   an Atliq Enterprise RAG service and an admin key
    ATLIQ_AB_URL,  ATLIQ_AB_KEY    an Atliq AgentBuilder service and a key (it decides approvals, so it must hold the
                                   role the sample policy requires, ``finance_lead``)
    ATLIQ_AB_AGENT_SPEC            (optional) path to an agent spec YAML to create instead of the sample

Run with ``make integration`` (or ``pytest -m integration``). Nothing here has been run against the products
themselves in the repository's own CI: no product container is available there.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

import pytest
import yaml

from atliq.agents import ApprovalDecision, Principal
from atliq.agents.client import Client as AgentBuilderClient
from atliq.export import ProjectFiles, render_agent_project, sample_agent_spec
from atliq.rag.client import Client as RagClient

pytestmark = pytest.mark.integration

RAG_URL, RAG_KEY = os.environ.get("ATLIQ_RAG_URL"), os.environ.get("ATLIQ_RAG_KEY")
AB_URL, AB_KEY = os.environ.get("ATLIQ_AB_URL"), os.environ.get("ATLIQ_AB_KEY")

needs_rag = pytest.mark.skipif(not (RAG_URL and RAG_KEY), reason="set ATLIQ_RAG_URL and ATLIQ_RAG_KEY")
needs_ab = pytest.mark.skipif(not (AB_URL and AB_KEY), reason="set ATLIQ_AB_URL and ATLIQ_AB_KEY")


def unique(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


@needs_rag
async def test_rag_quickstart_ingest_query_answer_and_export() -> None:
    async with RagClient(base_url=RAG_URL or "", api_key=RAG_KEY or "") as rag:
        assert (await rag.health())
        name = unique("sdk-it")
        collection = await rag.collections.create(name, description="created by the SDK integration tests")
        try:
            upload = await rag.documents.upload(
                collection.id, b"# Refunds\n\nAnnual plans can be refunded within 30 days of purchase.\n",
                filename="refunds.md", metadata={"allowed_roles": ["public"]},
            )
            if upload.job is not None:
                await rag.jobs.wait(upload.job.id, timeout=120)
            result = await rag.query(collection.id, "refund window for annual plans", top_k=3)
            assert result.hits and "30 days" in result.hits[0].text
            hosted = rag.pipeline(name)
            answer = await hosted.answer("How long is the refund window for annual plans?")
            assert answer.answer and answer.citations
            exported = await rag.collections.export(collection.id, include_documents=True)
            files = ProjectFiles.from_zip_bytes(exported)
            assert "atliq.toml" in files and "spec/pipeline.yaml" in files
        finally:
            await rag.collections.delete(collection.id)


@needs_ab
async def test_agentbuilder_quickstart_run_export_and_approval() -> None:
    spec_path = os.environ.get("ATLIQ_AB_AGENT_SPEC")
    spec = yaml.safe_load(Path(spec_path).read_text(encoding="utf-8")) if spec_path else sample_agent_spec()
    spec["metadata"]["id"] = unique("sdk-it")[:48]
    async with AgentBuilderClient(base_url=AB_URL or "", api_key=AB_KEY or "") as ab:
        report = await ab.agents.validate(spec)
        assert not report.get("errors"), report
        agent = await ab.agents.create(spec)
        try:
            run = await ab.runs.create(
                agent.id, {"order_id": "O-1042", "message": "I want a refund"},
                principal=Principal("it-user", ["care"]), wait=20,
            )
            run = await ab.runs.wait(run.id, timeout=60)
            if run.awaiting_approval:
                pending = [a for a in (await ab.approvals.list(run_id=run.id)).items if a.status == "pending"]
                assert pending
                # the approver is the calling key (its name and roles), not something the request names
                await ab.approvals.decide(pending[0].id, "approve", comment="integration test")
                run = await ab.runs.wait(run.id, timeout=60)
            assert run.status in ("succeeded", "failed")
            with tempfile.TemporaryDirectory() as tmp:
                await ab.agents.export(agent.id, dest=tmp)
                assert (Path(tmp) / "atliq.toml").exists()
        finally:
            await ab.agents.delete(agent.id)


@needs_ab
async def test_code_project_deploy_and_run() -> None:
    spec = sample_agent_spec()
    spec["metadata"]["id"] = unique("sdk-proj")[:48]
    files = render_agent_project(spec, name=spec["metadata"]["id"])
    with tempfile.TemporaryDirectory() as tmp:
        files.write_to(tmp)
        async with AgentBuilderClient(base_url=AB_URL or "", api_key=AB_KEY or "") as ab:
            deployment = await ab.projects.deploy(tmp, name=spec["metadata"]["id"])
            deployment = await deployment.wait(timeout=600)
            assert deployment.status not in ("failed", "error"), deployment.error
            remote = ab.agent(spec["metadata"]["id"])
            handle = await remote.run({"order_id": "O-1", "message": "hello"}, principal=Principal("it-user", ["care"]))
            result = await handle.result()
            assert result is not None
            await ab.projects.delete(deployment.id)


def test_decisions_are_plain_serializable_models() -> None:
    """Always runs: the decision objects sent through ``approvals.decide`` serialize cleanly."""
    d = ApprovalDecision(approval_id="apr_1", decision="edit", approver=Principal("u", ["r"]), edits={"amount": 1})
    assert ApprovalDecision.model_validate_json(d.model_dump_json()) == d
