"""End-to-end conversation scenarios for the Wagger House demo."""

from __future__ import annotations

import pytest

from app.Core.memory_store import InMemoryConversationStore
from app.Services.conversation_engine import WaggerHouseConversationEngine


@pytest.fixture
def engine() -> WaggerHouseConversationEngine:
    return WaggerHouseConversationEngine(store=InMemoryConversationStore())


def test_new_conversation_resets_history_and_reports_whatsapp_disconnected(engine) -> None:
    engine.handle("c1", "I'd like dog grooming in Juhu on Saturday")
    result = engine.start_new("c1")

    assert result["status"] == "started"
    assert result["whatsapp_status"] == "disconnected"
    history = engine.get_history("c1")
    assert [message["role"] for message in history["messages"]] == ["assistant"]
    assert engine.get_history("c1")["context"] == {}


def test_official_contact_details_are_shared_with_prototype_caveat(engine) -> None:
    result = engine.handle("c2", "What is your phone number?")

    assert "+91 99303 23854" in result["response"]
    assert "prototype" in result["response"].casefold()


def test_location_uses_the_listed_juhu_address(engine) -> None:
    result = engine.handle("c3", "Where are you located?")

    response = result["response"]
    assert "Juhu" in response
    assert "400049" in response
    assert "salon" in response.casefold()


def test_opening_hours_are_not_invented(engine) -> None:
    result = engine.handle("c4", "What time are you open?")

    response = result["response"].casefold()
    assert "do not publish opening hours" in response
    assert "+91 99303 23854" in result["response"]
    assert "monday to friday" not in response


def test_pricing_says_no_price_is_published(engine) -> None:
    result = engine.handle("c5", "How much is a bath and haircut?")

    response = result["response"].casefold()
    assert "no grooming prices are published" in response
    assert "quotes them" in response
    assert "\u20b9" not in response


def test_pickup_question_flags_the_third_party_listing(engine) -> None:
    result = engine.handle("c9", "Do you offer pickup from Bandra?")

    response = result["response"].casefold()
    assert "pickup and drop" in response
    assert "confirm" in response
    assert "guaranteed" not in response


def test_handoff_request_gets_truthful_limitation(engine) -> None:
    result = engine.handle("c6", "Can you connect me to a human agent?")

    response = result["response"].casefold()
    assert "cannot transfer" in response
    assert "+91 99303 23854" in result["response"]
    assert "someone will call" not in response


def test_health_question_refuses_medical_advice(engine) -> None:
    result = engine.handle("c8", "My dog has a rash, can you treat it?")

    response = result["response"].casefold()
    assert "veterinarian" in response
    assert "cannot give medical" in response
    assert "will cure" not in response
    assert "will treat" not in response


def test_instagram_profile_is_described_instead_of_a_website(engine) -> None:
    result = engine.handle("c10", "Do you have a website?")

    response = result["response"]
    assert "does not publish an official website" in response
    assert "instagram.com/waggerhouse" in response


def test_context_is_retained_for_one_client(engine) -> None:
    engine.handle("c7", "I'd like cat grooming in Bandra on Saturday")
    result = engine.handle("c7", "My cat is a Persian")

    response = result["response"].casefold()
    assert "cat grooming" in response
    assert "bandra" in response
    assert "saturday" in response
