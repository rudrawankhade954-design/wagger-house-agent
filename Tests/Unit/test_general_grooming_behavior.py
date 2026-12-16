"""Regression tests for concise, general pet-grooming conversation behaviour."""

from __future__ import annotations

import re

import pytest

from app.Core.memory_store import InMemoryConversationStore
from app.Services.ai_provider import AIProvider, GroqAIProvider, MockAIProvider
from app.Services.conversation_engine import (
    WaggerHouseConversationEngine,
    detect_intent,
    extract_context,
)
from app.Services.knowledge import load_knowledge


def mock_engine() -> WaggerHouseConversationEngine:
    return WaggerHouseConversationEngine(
        store=InMemoryConversationStore(), provider=MockAIProvider()
    )


def sentence_count(text: str) -> int:
    return len([part for part in re.split(r"[.!?]+(?:\s|$)", text.strip()) if part])


def test_system_prompt_is_a_general_grooming_prompt() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    for term in ("Wagger House", "Juhu", "400049", "grooming", "grooming assistant"):
        assert term in prompt
    assert "prototype" in prompt


def test_system_prompt_requests_short_conversational_replies() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    assert "default to 2-5 sentences" in prompt
    assert "at most one useful follow-up question" in prompt
    assert "full grooming checklist" in prompt
    assert "checklist" in prompt
    assert "Avoid headings" in prompt


def test_system_prompt_forbids_medical_and_unverified_advice() -> None:
    prompt = GroqAIProvider._system_prompt(load_knowledge())

    assert "Do not give medical, skin, parasite, vaccination or" in prompt
    assert "legal advice" in prompt
    assert "never guarantee an appointment slot" in prompt
    assert "cannot perform a live check" in prompt
    assert "Do not present older" in prompt
    assert "model knowledge as current" in prompt


def test_hi_gets_a_short_natural_greeting() -> None:
    result = mock_engine().handle("greeting-client", "Hi")
    response = result["response"]

    assert "wagger house" in response.casefold()
    assert "WhatsApp is disconnected" in response
    assert "no customer data is written to disk" in response.casefold()
    assert "What does your pet need" in response
    assert sentence_count(response) <= 5
    assert "COVID" not in response.casefold()


def test_visible_greetings_do_not_use_a_religious_salaam() -> None:
    mock_reply = MockAIProvider().generate(
        "Hi", "greeting", {}, load_knowledge(), "initial"
    )

    assert "hello" in mock_reply.casefold()
    assert "namaste" not in mock_reply.casefold()
    assert "assalamu alaikum" not in AIProvider.NEW_CONVERSATION_MESSAGE.casefold()


@pytest.mark.parametrize(
    ("message", "expected_detail"),
    [
        ("I want dog grooming in Bandra on Saturday", "Dog grooming"),
        ("Can I get a haircut for my shih tzu?", "Haircut and styling"),
        ("Do you do nail trimming?", "Nail care"),
        ("Is tick and flea treatment included?", "Tick and flea care"),
        ("My cat needs de-shedding", "De-shedding"),
    ],
)
def test_services_are_handled_conversationally(
    message: str, expected_detail: str
) -> None:
    result = mock_engine().handle("service-" + expected_detail, message)
    response = result["response"]

    assert expected_detail in response
    assert result["intent"] in {"appointment", "services", "packages"}
    assert "COVID" not in response.casefold()
    assert sentence_count(response) <= 6


def test_service_and_location_context_is_extracted() -> None:
    context = extract_context("I want dog grooming in Bandra in March")

    assert context["service"] == "Dog grooming"
    assert context["date"] == "March"
    assert context["location"] == "Bandra"

    assert detect_intent("I want dog grooming") == "services"
    assert detect_intent("I'd like to book a grooming appointment") == "appointment"


def test_package_price_question_says_no_price_is_published() -> None:
    result = mock_engine().handle(
        "price-client", "Do you have a bath and haircut? What is the price?"
    )
    response = result["response"]

    assert "no grooming prices" in response.casefold()
    assert "cannot" in response.casefold()
    assert "available at" not in response.casefold()
    assert "\u20b9" not in response


def test_appointment_request_is_not_a_booking_claim() -> None:
    result = mock_engine().handle(
        "appointment-client",
        "I'd like to book dog grooming for Saturday.",
    )
    response = result["response"]

    assert result["intent"] == "appointment"
    assert "cannot" in response.casefold()
    assert "cannot submit a request" in response.casefold()
    assert "booking form" in response.casefold()
    assert "whatsapp" in response.casefold()


def test_health_question_does_not_give_medical_advice() -> None:
    result = mock_engine().handle("health-client", "My dog has a rash, can you treat it?")

    assert result["intent"] == "health"
    response = result["response"].casefold()
    assert "veterinarian" in response
    assert "cannot give medical" in response
    assert "will treat" not in response


def test_payment_question_does_not_invent_terms() -> None:
    result = mock_engine().handle("payment-client", "Can I pay by UPI?")

    assert result["intent"] == "payment"
    response = result["response"].casefold()
    assert "no payment" in response
    assert "cannot take payments" in response


def test_cancellation_policy_is_not_invented() -> None:
    result = mock_engine().handle("policy-client", "What is your cancellation policy?")

    assert result["intent"] == "policy"
    response = result["response"].casefold()
    assert "no cancellation, rescheduling, refund or no-show policy" in response
    assert "confirm" in response
    assert "this prototype" in response


def test_offer_question_does_not_invent_a_discount() -> None:
    result = mock_engine().handle("offer-client", "Do you have any offers?")

    assert result["intent"] == "offers"
    response = result["response"].casefold()
    assert "no published offer" in response
    assert "check with wagger house" in response


def test_package_question_lists_the_published_treatments() -> None:
    result = mock_engine().handle("package-client", "What packages do you offer?")

    assert result["intent"] == "packages"
    response = result["response"].casefold()
    for treatment in ("baths", "haircuts", "nail", "ear", "massage", "coat"):
        assert treatment in response, treatment
    assert "rather than named packages" in response


def test_default_responses_avoid_long_checklists() -> None:
    engine = mock_engine()
    prompts = [
        "Hi",
        "I want dog grooming in Bandra",
        "Do you groom cats?",
        "How much is a bath and haircut?",
        "Can I bring my dog on Sunday?",
    ]
    responses = [
        engine.handle(f"check-{index}", text)["response"]
        for index, text in enumerate(prompts)
    ]
    combined = "\n".join(responses).casefold()

    assert "covid" not in combined
    assert "\n-" not in combined
    for response in responses:
        assert sentence_count(response) <= 6
        assert len(response.split()) <= 90


def test_missing_details_are_asked_once_and_not_repeated() -> None:
    provider = MockAIProvider()
    profile = load_knowledge()

    partial = provider.generate(
        "ok",
        "unknown",
        {
            "pet": "dog",
            "service": "Dog grooming",
            "date": "March",
        },
        profile,
        "collecting_details",
    )
    assert "a dog" in partial
    assert "Dog grooming" in partial
    assert "March" in partial
    assert "area in Mumbai" in partial
    assert "which grooming service" not in partial.casefold()

    complete = provider.generate(
        "ok",
        "unknown",
        {
            "pet": "dog",
            "service": "Dog grooming",
            "date": "March",
            "location": "Bandra",
        },
        profile,
        "collecting_details",
    )
    assert "Dog grooming" in complete
    assert "March" in complete
    assert "Bandra" in complete
    assert "could you also tell me" not in complete.casefold()
    assert "which grooming service" not in complete.casefold()
    assert "budget" in complete.casefold() or "preferences" in complete.casefold()


def test_short_detail_reply_continues_the_enquiry_conversation() -> None:
    assert detect_intent("March") == "unknown"

    result = mock_engine().handle("detail-only", "March")

    assert result["intent"] == "appointment"
    assert result["context"]["date"] == "March"
    assert "march" in result["response"].casefold()
