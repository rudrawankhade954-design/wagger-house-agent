"""Regression tests for accepting a customer's own amount safely.

A customer's budget is enquiry context, never a business price. All Groq paths
use mocked HTTP transport.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from app.Core.memory_store import InMemoryConversationStore
from app.Services.ai_provider import GroqAIProvider, MockAIProvider
from app.Services.conversation_engine import (
    WaggerHouseConversationEngine,
    extract_context,
)
from app.Services.knowledge import load_knowledge

TEST_KEY = "budget-fix-test-key-not-a-real-secret"
TEST_MODEL = "budget-fix-test-model"


def completion(text: str) -> bytes:
    return json.dumps(
        {"choices": [{"message": {"role": "assistant", "content": text}}]}
    ).encode("utf-8")


def provider_replying(*replies: str) -> tuple[GroqAIProvider, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    remaining = list(replies)

    def transport(url: str, headers: dict[str, str], payload: bytes, timeout: float):
        calls.append(
            {
                "url": url,
                "headers": dict(headers),
                "payload": json.loads(payload.decode("utf-8")),
            }
        )
        text = remaining.pop(0) if remaining else "Which grooming service are you interested in?"
        return 200, completion(text)

    provider = GroqAIProvider(
        api_key=TEST_KEY,
        model=TEST_MODEL,
        transport=transport,
        sleep_func=lambda _delay: None,
    )
    return provider, calls


def engine_replying(
    *replies: str,
) -> tuple[WaggerHouseConversationEngine, list[dict[str, Any]]]:
    provider, calls = provider_replying(*replies)
    engine = WaggerHouseConversationEngine(
        store=InMemoryConversationStore(), provider=provider
    )
    return engine, calls


def test_customer_budget_without_currency_asks_for_clarification() -> None:
    safe_reply = "Thanks for sharing your budget. Which currency should I use?"
    engine, _calls = engine_replying(safe_reply)
    result = engine.handle("budget-no-currency", "My budget is around 75000.")

    assert result["provider_status"] == "groq_ready"
    assert result["response"] == safe_reply
    assert "currency" in result["response"].casefold()
    assert "unverified claim" not in result["response"].casefold()
    assert result["context"]["budget_currency"] == "unclear"


def test_customer_budget_in_rupees_accepted_and_noted() -> None:
    safe_reply = "Thanks! I've noted your budget of \u20b975,000."
    engine, _calls = engine_replying(safe_reply)
    result = engine.handle("budget-inr", "My budget is \u20b975,000 for dog grooming.")

    assert result["provider_status"] == "groq_ready"
    assert "\u20b975,000" in result["response"]
    assert "unverified claim" not in result["response"].casefold()


def test_customer_budget_with_question_is_echoed_safely() -> None:
    safe_reply = (
        "Thanks for your budget of \u20b975,000. I can't confirm which package fits "
        "this budget, but I can help shape the enquiry."
    )
    engine, _calls = engine_replying(safe_reply)
    result = engine.handle(
        "budget-package-possible",
        "I have \u20b975,000. Is the Comfort Groom package possible?",
    )

    assert result["provider_status"] == "groq_ready"
    assert "\u20b975,000" in result["response"]
    # The AI's own self-disclaimer is filtered out of the reply; the
    # customer's budget must still be echoed and nothing confirmed.
    assert "shape the enquiry" not in result["response"].casefold()
    assert "we confirm" not in result["response"].casefold()


def test_budget_context_accumulates_across_multiple_messages() -> None:
    engine, calls = engine_replying(
        "Thanks! I've noted your budget of \u20b975,000. Which area of Mumbai are you in?",
        "Noted: your budget is \u20b975,000 and you are in Bandra.",
        "Thanks, I've recorded your March preference with a \u20b975,000 budget.",
    )
    first = engine.handle(
        "budget-multi", "My budget is \u20b975,000 for dog grooming."
    )
    second = engine.handle("budget-multi", "In Bandra.")
    third = engine.handle("budget-multi", "In March.")

    assert first["provider_status"] == "groq_ready"
    assert second["provider_status"] == "groq_ready"
    assert third["provider_status"] == "groq_ready"
    assert "\u20b975,000" in json.dumps(calls[1]["payload"], ensure_ascii=False)
    assert "Bandra" in json.dumps(calls[1]["payload"], ensure_ascii=False)
    assert "March" in json.dumps(calls[2]["payload"], ensure_ascii=False)
    history = engine.get_history("budget-multi")
    assert history["context"]["budget"] == "\u20b975,000"
    assert history["context"]["service"] == "Dog grooming"
    assert history["context"]["location"] == "Bandra"
    assert history["context"]["date"] == "March"


def test_groq_presents_customer_budget_as_business_price_blocked() -> None:
    blocked, _calls = engine_replying(
        "Wagger House dog grooming costs \u20b975,000."
    )
    result = blocked.handle("budget-attribution", "My budget is \u20b975,000.")

    assert result["provider_status"] == "groq_guardrail"
    assert "costs \u20b975,000" not in result["response"]


def test_groq_invents_package_price_blocked() -> None:
    blocked, _calls = engine_replying(
        "The Comfort Groom package is available at \u20b91,111."
    )
    result = blocked.handle("budget-invented-price", "Find me a grooming package.")

    assert result["provider_status"] == "groq_guardrail"
    assert "\u20b91,111" not in result["response"]
    assert "available at" not in result["response"].casefold()


def test_groq_unsafe_answer_returns_useful_safe_fallback() -> None:
    unsafe_cases = [
        "Your appointment is confirmed and the price is \u20b975,000.",
        "Your payment has been received and your slot is booked.",
        "Appointments are available with 20% off.",
        "Your groomer is on the way for 11 am.",
    ]

    for unsafe_output in unsafe_cases:
        engine, _calls = engine_replying(unsafe_output)
        result = engine.handle("unsafe-" + uuid4().hex, "Can you book it?")

        assert result["provider_status"] == "groq_guardrail"
        assert result["response"]
        assert "unverified claim" not in result["response"].casefold()
        assert "appointment is confirmed" not in result["response"].casefold()
        assert "payment has been received" not in result["response"].casefold()
        assert "appointments are available" not in result["response"].casefold()
        assert "groomer is on the way" not in result["response"].casefold()
        assert (
            "share" in result["response"].casefold()
            or "tell" in result["response"].casefold()
            or "let me know" in result["response"].casefold()
        )


def test_groq_genuine_api_failure_is_honest_error() -> None:
    def failing_transport(url: str, headers: dict[str, str], payload: bytes, timeout: float):
        raise ConnectionError("network failure")

    provider = GroqAIProvider(
        api_key=TEST_KEY,
        model=TEST_MODEL,
        transport=failing_transport,
        sleep_func=lambda _delay: None,
    )
    engine = WaggerHouseConversationEngine(
        store=InMemoryConversationStore(), provider=provider
    )
    result = engine.handle("genuine-failure", "Any message.")

    assert result["provider_status"] == "groq_error"
    assert "error" in result
    assert (
        "unavailable" in result["error"].casefold()
        or "timeout" in result["error"].casefold()
    )


def test_no_misleading_promises_about_handoff() -> None:
    engine, _calls = engine_replying(
        "I'll forward your enquiry to a Wagger House representative."
    )
    result = engine.handle("no-handoff", "Can someone call me?")
    assert result["provider_status"] == "groq_guardrail"
    assert "This demonstration cannot transfer your enquiry" in result["response"]
    assert "+91 99303 23854" in result["response"]

    callback_engine, _callback_calls = engine_replying("A representative will call you.")
    callback_result = callback_engine.handle("callback-promise", "Can someone call me?")
    assert callback_result["provider_status"] == "groq_guardrail"
    assert "This demonstration cannot transfer your enquiry" in callback_result["response"]

    offer_engine, _offer_calls = engine_replying(
        "That is a listing. Would you like me to pass that on?"
    )
    offer_result = offer_engine.handle("handoff-offer", "What is a bath and haircut price?")
    assert offer_result["provider_status"] == "groq_guardrail"
    # No handoff language is ever promised. A price question instead gets the
    # truthful no-published-price answer rather than the handoff notice.
    assert "pass that on" not in offer_result["response"].casefold()
    assert "no grooming prices are published" in offer_result["response"].casefold()


def test_system_prompt_forbids_misleading_promises() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())
    assert "There is no live handoff" in prompt
    assert "never claim" in prompt
    assert "Do NOT claim you can check live availability" in prompt


def test_mock_provider_handles_budget_without_currency() -> None:
    engine = WaggerHouseConversationEngine(store=InMemoryConversationStore())
    result = engine.handle("mock-budget-no-currency", "My budget is around 75000.")

    assert "currency" in result["response"].casefold()
    assert "unverified claim" not in result["response"].casefold()
    assert "75000" in result["response"]


def test_mock_provider_handles_budget_with_currency() -> None:
    engine = WaggerHouseConversationEngine(store=InMemoryConversationStore())
    result = engine.handle(
        "mock-budget-with-currency", "My budget is \u20b975,000 for dog grooming."
    )

    assert "\u20b975,000" in result["response"]
    assert "unverified claim" not in result["response"].casefold()


def test_safe_fallback_includes_context_details() -> None:
    engine, _calls = engine_replying(
        "Wagger House dog grooming costs \u20b975,000 for your pet."
    )
    result = engine.handle(
        "fallback-context",
        "My budget is \u20b975,000 for dog grooming in Bandra in March.",
    )

    assert result["provider_status"] == "groq_guardrail"
    assert "\u20b975,000" in result["response"]
    assert "Bandra" in result["response"]
    assert "March" in result["response"]
    assert "can confirm" not in result["response"].casefold()
    assert "we confirm" not in result["response"].casefold()
    assert "please contact wagger house directly" not in result["response"].casefold()
    assert "verify current details" not in result["response"].casefold()


def test_safe_fallback_does_not_redirect_to_contact_when_details_complete() -> None:
    engine, _calls = engine_replying(
        "Your appointment is confirmed for dog grooming.",
        "Your appointment is confirmed for March.",
        "Your appointment is confirmed for \u20b980,000.",
    )
    engine.handle("fallback-complete", "I'd like dog grooming in Bandra in March")
    engine.handle("fallback-complete", "For my labrador")
    result = engine.handle("fallback-complete", "My budget is \u20b980,000.")

    # This reply is unsafe and should be replaced by the deterministic fallback.
    assert result["provider_status"] == "groq_guardrail"
    response = result["response"].casefold()
    assert "dog grooming" in response
    assert "march" in response
    assert "please contact wagger house directly" not in response
    assert "verify current details" not in response
    assert "appointment is confirmed" not in response


def test_explicit_amount_without_budget_keyword() -> None:
    safe_reply = "Thanks for mentioning \u20b975,000. Which currency should I use?"
    engine, _calls = engine_replying(safe_reply)
    result = engine.handle(
        "explicit-amount", "I'm looking at \u20b975,000 for cat grooming."
    )

    assert result["provider_status"] == "groq_ready"
    assert "\u20b975,000" in result["response"]
    assert "unverified claim" not in result["response"].casefold()
    assert (
        extract_context("I'm looking at \u20b975,000 for cat grooming.")["budget"]
        == "\u20b975,000"
    )


def test_mock_provider_is_used_for_deterministic_local_mode() -> None:
    provider = MockAIProvider()
    profile = load_knowledge()
    reply = provider.generate("hello", "greeting", {}, profile, "initial")
    assert "Wagger House" in reply
