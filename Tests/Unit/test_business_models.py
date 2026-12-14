from __future__ import annotations

from app.Services.knowledge import load_evidence_ledger, load_knowledge, load_sources


def test_profile_loads_verified_business_identity() -> None:
    profile = load_knowledge()

    assert profile.name == "Wagger House"
    assert profile.website == "https://www.instagram.com/waggerhouse/"
    assert "reviewed" in profile.website_status.casefold()

    location = profile.fact("location")
    assert location is not None
    assert "Juhu" in location.value
    assert "400049" in location.value
    assert location.safe_to_state is True


def test_every_fact_has_provenance_and_a_source_date() -> None:
    profile = load_knowledge()

    assert profile.facts
    for fact in profile.facts:
        assert fact.key, "fact key missing"
        assert fact.value, fact.key
        assert fact.confidence, fact.key
        assert fact.source_url and fact.source_url.startswith("https://"), fact.key
        assert fact.source_date == "2026-12-13", fact.key
        assert isinstance(fact.safe_to_state, bool)


def test_contact_and_hours_facts_are_safe_to_state() -> None:
    profile = load_knowledge()

    for key in (
        "phone",
        "whatsapp",
        "instagram",
        "location",
        "hours",
        "services",
        "booking",
        "pricing",
    ):
        fact = profile.fact(key)
        assert fact is not None, key
        assert fact.safe_to_state is True, key

    phone = profile.fact("phone")
    assert phone is not None
    assert "+91 99303 23854" in phone.value

    whatsapp = profile.fact("whatsapp")
    assert whatsapp is not None
    assert "919930323854" in whatsapp.value

    instagram = profile.fact("instagram")
    assert instagram is not None
    assert "instagram.com/waggerhouse" in instagram.value


def test_services_cover_dog_and_cat_grooming() -> None:
    profile = load_knowledge()

    services = profile.fact("services")
    cats = profile.fact("cats")
    assert services is not None
    assert cats is not None

    joined = " ".join((services.value, cats.value)).casefold()
    for term in ("dog", "cat", "bath", "nail", "massage", "coat"):
        assert term in joined, term


def test_no_named_packages_are_published() -> None:
    profile = load_knowledge()

    assert profile.packages == ()
    assert profile.promotions == ()


def test_pricing_fact_says_no_price_is_published() -> None:
    profile = load_knowledge()

    pricing = profile.fact("pricing")
    assert pricing is not None
    assert "no grooming prices are published" in pricing.value.casefold()
    assert pricing.safe_to_state is True


def test_pickup_and_drop_is_labelled_as_third_party() -> None:
    profile = load_knowledge()

    pickup = profile.fact("pickup_drop")
    assert pickup is not None
    assert pickup.confidence == "third_party_press_listing"
    assert "confirm" in pickup.caveat.casefold()
    assert "Juhu" in pickup.value


def test_unknown_topics_cover_live_and_sensitive_claims() -> None:
    profile = load_knowledge()
    joined = " ".join(profile.unknown_topics).casefold()

    for term in (
        "price",
        "availability",
        "refund",
        "payment",
        "policy",
        "offer",
        "handoff",
        "hours",
    ):
        assert term in joined, term


def test_sources_are_public_and_dated() -> None:
    sources = load_sources()

    assert len(sources) >= 8
    assert all(source["source"].startswith("https://") for source in sources)
    assert all("2026-12-13" in source.get("fetched", "2026-12-13") for source in sources)


def test_evidence_ledger_has_public_sources_and_conservative_flags() -> None:
    ledger = load_evidence_ledger()

    assert ledger
    allowed = {"verified", "third_party_editorial", "third_party_directory"}
    for entry in ledger:
        assert entry["source"].startswith("https://")
        assert entry["status"] in allowed
        assert isinstance(entry["safe_to_state"], bool)
