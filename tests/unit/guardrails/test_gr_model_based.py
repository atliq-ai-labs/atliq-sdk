"""Grounding, topic and content safety (the guardrails that can use a model)."""

from __future__ import annotations

import pytest

from atliq.errors import ConfigurationError, NotSpecCompatible
from atliq.guardrails.catalog import ContentSafety, Grounding, Topic
from atliq.guardrails.catalog.grounding import citation_markers
from atliq.guardrails.catalog.topic import BagOfWordsEmbedder, cosine
from atliq.testing import MockModel, json, text

RETRIEVED = [
    {"n": 1, "id": "c1", "text": "Annual plans can be refunded within 30 days."},
    {"n": 2, "id": "c2", "text": "Monthly plans cannot be refunded."},
]


# --- grounding ---------------------------------------------------------------------------------


def test_citation_markers() -> None:
    assert citation_markers("See [1] and [2, 3]. Also [x] and [12].") == [1, 2, 3, 12]


async def test_grounding_citations_pass(make_ctx) -> None:  # type: ignore[no-untyped-def]
    result = await Grounding().check(make_ctx("output", retrieved=RETRIEVED), "Refunds take 30 days [1]; monthly is excluded [2].")
    assert result.action == "allow"
    assert result.details["citations"] == [1, 2]


async def test_grounding_needs_a_citation(make_ctx) -> None:  # type: ignore[no-untyped-def]
    result = await Grounding().check(make_ctx("output", retrieved=RETRIEVED), "Refunds take 30 days.")
    assert result.action == "block" and "no citations" in (result.reason or "")


async def test_grounding_rejects_unknown_markers(make_ctx) -> None:  # type: ignore[no-untyped-def]
    result = await Grounding().check(make_ctx("output", retrieved=RETRIEVED), "Refunds take 30 days [1][7].")
    assert result.action == "block"
    assert result.details["unknown"] == [7]


async def test_grounding_warn_action(make_ctx) -> None:  # type: ignore[no-untyped-def]
    result = await Grounding(action="warn").check(make_ctx("output", retrieved=RETRIEVED), "No citation here")
    assert result.action == "warn"


async def test_grounding_llm_mode(make_ctx) -> None:  # type: ignore[no-untyped-def]
    g = Grounding(mode="llm", min_support=0.7)
    assert g.uses_model
    good = MockModel([json({"support": 0.9, "unsupported": []})])
    assert (await g.check(make_ctx("output", retrieved=RETRIEVED, model=good), "Refunds take 30 days.")).action == "allow"
    bad = MockModel([json({"support": 0.4, "unsupported": ["Refunds take 90 days"]})])
    result = await g.check(make_ctx("output", retrieved=RETRIEVED, model=bad), "Refunds take 90 days.")
    assert result.action == "block"
    assert result.details["unsupported"] == ["Refunds take 90 days"]
    garbled = MockModel([text("looks fine to me")])
    assert (await g.check(make_ctx("output", retrieved=RETRIEVED, model=garbled), "x")).action == "block"


async def test_grounding_llm_mode_without_excerpts_does_not_call_the_model(make_ctx) -> None:  # type: ignore[no-untyped-def]
    model = MockModel([json({"support": 1.0})])
    result = await Grounding(mode="llm").check(make_ctx("output", model=model), "An answer")
    assert result.action == "block" and model.call_count == 0


def test_grounding_min_support_range() -> None:
    with pytest.raises(ValueError):
        Grounding(min_support=1.5)


# --- topic -------------------------------------------------------------------------------------


async def test_topic_embedding_allow_and_deny(make_ctx) -> None:  # type: ignore[no-untyped-def]
    g = Topic(allow=["refund policy for orders", "shipping and delivery"], deny=["politics and elections"], method="embedding")
    assert not g.uses_model
    ctx = make_ctx("input")
    ok = await g.check(ctx, "What is the refund policy for my order?")
    assert ok.action == "allow" and ok.details["topic"] == "refund policy for orders"
    off = await g.check(ctx, "Who will win the next elections?")
    assert off.action == "block"
    unrelated = await g.check(ctx, "Tell me about quantum chromodynamics")
    assert unrelated.action == "block" and "outside the allowed topics" in (unrelated.reason or "")


async def test_topic_embedding_with_a_custom_embedder(make_ctx) -> None:  # type: ignore[no-untyped-def]
    class Fake:
        async def embed_query(self, t: str) -> list[float]:
            return [1.0, 0.0] if "cat" in t else [0.0, 1.0]

    g = Topic(allow=["cats"], method="embedding", embedder=Fake())
    assert (await g.check(make_ctx("input"), "my cat is cute")).action == "allow"
    assert (await g.check(make_ctx("input"), "stock prices")).action == "block"
    with pytest.raises(NotSpecCompatible):
        g.to_spec()


async def test_topic_llm_method(make_ctx) -> None:  # type: ignore[no-untyped-def]
    model = MockModel(
        [
            json({"allowed": True, "matched": "refunds", "reason": "ok"}),
            json({"allowed": False, "matched": None, "reason": "about cooking"}),
            text("maybe"),
        ]
    )
    g = Topic(allow=["refunds"], deny=["cooking"])
    assert g.uses_model
    ctx = make_ctx("input", model=model)
    assert (await g.check(ctx, "refund please")).action == "allow"
    off = await g.check(ctx, "pasta recipe")
    assert off.action == "block" and "about cooking" in (off.reason or "")
    assert (await g.check(ctx, "hmm")).action == "block"  # unparsable verdict fails closed
    prompt = model.requests[0].messages[0].text
    assert "refunds" in prompt and "cooking" in prompt


def test_topic_needs_allow_or_deny() -> None:
    with pytest.raises(ConfigurationError):
        Topic()


def test_bag_of_words_embedder_is_deterministic() -> None:
    import asyncio

    e = BagOfWordsEmbedder()
    a = asyncio.run(e.embed_query("refund policy"))
    b = asyncio.run(e.embed_query("Refunds policies"))
    assert a == asyncio.run(e.embed_query("refund policy"))
    assert cosine(a, b) > 0.9


# --- content safety ----------------------------------------------------------------------------


async def test_content_safety_blocks_flagged_categories(make_ctx) -> None:  # type: ignore[no-untyped-def]
    model = MockModel(
        [
            json({"flagged": [], "scores": {"hate": 0.01}}),
            json({"flagged": ["violence"], "scores": {"violence": 0.97}}),
            json({"flagged": [], "scores": {"harassment": 0.8}}),
            json({"flagged": ["spam"], "scores": {}}),
            text("???"),
        ]
    )
    g = ContentSafety()
    assert g.uses_model
    ctx = make_ctx("output", model=model)
    assert (await g.check(ctx, "hello")).action == "allow"
    blocked = await g.check(ctx, "something awful")
    assert blocked.action == "block" and blocked.details["flagged"] == ["violence"]
    by_score = await g.check(ctx, "rude text")  # a score at or above the threshold flags the category
    assert by_score.action == "block" and by_score.details["flagged"] == ["harassment"]
    assert (await g.check(ctx, "off-catalogue category")).action == "allow"  # 'spam' is not configured
    assert (await g.check(ctx, "garbled")).action == "block"


async def test_content_safety_only_checks_configured_categories(make_ctx) -> None:  # type: ignore[no-untyped-def]
    model = MockModel([json({"flagged": ["violence"], "scores": {}})])
    g = ContentSafety(categories=("hate",))
    assert (await g.check(make_ctx("output", model=model), "x")).action == "allow"
    assert "hate" in model.requests[0].messages[0].text


async def test_content_safety_needs_a_model(make_ctx) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(RuntimeError, match="needs a model"):
        await ContentSafety().check(make_ctx("output"), "x")
