"""Conversation engine: intent, context and provenance-safe replies."""

from __future__ import annotations

import re
from typing import Any

from app.Core.memory_store import InMemoryConversationStore
from app.Models.business import BusinessProfile
from app.Services.ai_provider import (
    MAX_CONVERSATION_MESSAGES,
    AIProvider,
    FalseHandoffError,
    ProviderError,
    ProviderStatus,
    UnsafeResponseError,
    create_provider,
    describe_provider,
    status_for_provider,
)
from app.Services.knowledge import load_knowledge

MONTHS = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

WEEKDAYS = (
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
)

# Service names as the business presents them. Ordered so longer or more
# specific phrases win before shorter ones.
SERVICES = (
    ("dog grooming", "Dog grooming"),
    ("dog spa", "Dog grooming"),
    ("dog bath", "Dog grooming"),
    ("cat grooming", "Cat grooming"),
    ("cat spa", "Cat grooming"),
    ("cat bath", "Cat grooming"),
    ("pet grooming", "Pet grooming"),
    ("grooming", "Pet grooming"),
    ("full groom", "Full grooming session"),
    ("haircut", "Haircut and styling"),
    ("styling", "Haircut and styling"),
    ("trim", "Haircut and styling"),
    ("bath", "Bath and spa"),
    ("spa", "Bath and spa"),
    ("nail", "Nail care"),
    ("pedicure", "Nail care"),
    ("tick", "Tick and flea care"),
    ("flea", "Tick and flea care"),
    ("de-shedding", "De-shedding"),
    ("deshedding", "De-shedding"),
    ("shedding", "De-shedding"),
    ("dental", "Dental cleaning"),
    ("teeth", "Dental cleaning"),
    ("ear care", "Ear and eye care"),
    ("eye care", "Ear and eye care"),
    ("massage", "Massage"),
    ("medicated", "Medicated treatment"),
    ("skin", "Skin treatment"),
    ("coat", "Coat treatment"),
)

# Pet types are recorded as context only; the assistant never assumes which
# pet the customer has.
PETS = (
    ("senior dog", "senior pet"),
    ("senior cat", "senior pet"),
    ("senior", "senior pet"),
    ("anxious", "anxious pet"),
    ("nervous", "anxious pet"),
    ("rescue", "rescued pet"),
    ("special needs", "special-needs pet"),
    ("special need", "special-needs pet"),
    ("puppies", "puppy"),
    ("puppy", "puppy"),
    ("kittens", "kitten"),
    ("kitten", "kitten"),
    ("indie", "indie dog"),
    ("dog", "dog"),
    ("cat", "cat"),
)

# Breeds named by customers are acknowledged so the assistant can tie the
# enquiry to the right coat and handling, without pretending to know the pet.
BREEDS = (
    ("golden retriever", "Golden Retriever"),
    ("german shepherd", "German Shepherd"),
    ("cocker spaniel", "Cocker Spaniel"),
    ("shih tzu", "Shih Tzu"),
    ("lhasa apso", "Lhasa Apso"),
    ("british shorthair", "British Shorthair"),
    ("maine coon", "Maine Coon"),
    ("labrador", "Labrador"),
    ("beagle", "Beagle"),
    ("pug", "Pug"),
    ("pomeranian", "Pomeranian"),
    ("husky", "Husky"),
    ("rottweiler", "Rottweiler"),
    ("doberman", "Doberman"),
    ("dachshund", "Dachshund"),
    ("persian", "Persian cat"),
    ("siamese", "Siamese cat"),
    ("bengal", "Bengal cat"),
    ("ragdoll", "Ragdoll cat"),
    ("indie", "Indie dog"),
    ("pekingese", "Pekingese"),
    ("chow chow", "Chow Chow"),
)

# Mumbai localities are acknowledged so the assistant can tie the enquiry to
# the salon visit or pickup, without confirming coverage.
AREAS = (
    ("navi mumbai", "Navi Mumbai"),
    ("mumbai central", "Mumbai Central"),
    ("lower parel", "Lower Parel"),
    ("malabar hill", "Malabar Hill"),
    ("marine lines", "Marine Lines"),
    ("santacruz", "Santacruz"),
    ("vile parle", "Vile Parle"),
    ("prabhadevi", "Prabhadevi"),
    ("churchgate", "Churchgate"),
    ("kandivali", "Kandivali"),
    ("borivali", "Borivali"),
    ("ghatkopar", "Ghatkopar"),
    ("chembur", "Chembur"),
    ("versova", "Versova"),
    ("goregaon", "Goregaon"),
    ("bhandup", "Bhandup"),
    ("matunga", "Matunga"),
    ("byculla", "Byculla"),
    ("tardeo", "Tardeo"),
    ("juhu scheme", "Juhu Scheme"),
    ("dadar", "Dadar"),
    ("parel", "Parel"),
    ("worli", "Worli"),
    ("bandra", "Bandra"),
    ("juhu", "Juhu"),
    ("andheri", "Andheri"),
    ("powai", "Powai"),
    ("mulund", "Mulund"),
    ("kurla", "Kurla"),
    ("colaba", "Colaba"),
    ("sion", "Sion"),
    ("malad", "Malad"),
    ("thane", "Thane"),
    ("vashi", "Vashi"),
    ("belapur", "Belapur"),
    ("mumbai", "Mumbai"),
    ("lokhandwala", "Lokhandwala"),
)

PET_SIZES = (
    ("extra large", "extra large"),
    ("large breed", "large"),
    ("large dog", "large"),
    ("big dog", "large"),
    ("medium breed", "medium"),
    ("medium dog", "medium"),
    ("small breed", "small"),
    ("small dog", "small"),
    ("toy breed", "small"),
    ("puppy", "small"),
    ("kitten", "small"),
)

COATS = (
    ("double coat", "double coat"),
    ("long haired", "long coat"),
    ("long-haired", "long coat"),
    ("long coat", "long coat"),
    ("short haired", "short coat"),
    ("short-haired", "short coat"),
    ("short coat", "short coat"),
    ("curly coat", "curly coat"),
    ("curly", "curly coat"),
    ("woolly", "woolly coat"),
)

WORD_NUMBERS = {
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}

# A request for a person is normal enquiry behaviour; the demo simply cannot
# perform a transfer. Detected before the generic "contact" intent.
HUMAN_ASSISTANCE_RE = re.compile(
    r"\b(?:human|real\s+person|representative|live\s+agent|advisor|adviser)\b"
    r"|\b(?:speak|talk)\s+(?:to|with)\s+(?:a\s+)?"
    r"(?:human|person|representative|agent|someone|advisor|adviser|manager|team)\b"
    r"|\b(?:call|contact|get\s+back\s+to)\s+me\b"
    r"|\bcallback\b",
    re.IGNORECASE,
)

# A pure greeting is handled as a greeting; "Hi, I need a dog groom" is not.
GREETING_ONLY_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|namaste|namaskar)"
    r"(?:[\s,.!]*(?:there|sir|madam))?[\s,.!]*$",
    re.IGNORECASE,
)

WEBSITE_RE = re.compile(
    r"\b(?:website|web\s*site|official\s+site|waggerhouse)\b",
    re.IGNORECASE,
)
HOURS_RE = re.compile(
    r"\b(?:open|opening|closed|close|closing|hours|timings?|what\s+time\s+(?:do\s+you|are\s+you))\b",
    re.IGNORECASE,
)
CONTACT_RE = re.compile(
    r"\b(?:phone|telephone|contact|whatsapp|email|e-mail|number|instagram|facebook)\b"
    r"|\bcall\b",
    re.IGNORECASE,
)
LOCATION_RE = re.compile(
    r"\b(?:address|located|location|where\s+are\s+you|your\s+(?:office|place|salon)|"
    r"service\s+area|areas?\s+(?:you\s+)?cover|do\s+you\s+(?:cover|come|serve|visit)|"
    r"come\s+to\s+my\s+(?:home|place)|doorstep|pickup|pick[-\s]?up|drop|directions|landmark|kalika|juhu)\b",
    re.IGNORECASE,
)
APPOINTMENT_RE = re.compile(
    r"\b(?:appointment|appointments|book|booking|booked|reserve|reservation|"
    r"slots?|schedule|availability|available\s+(?:date|slot|day)|"
    r"groomer|groomers|visit|session|enquir(?:y|e|ies)|"
    r"can\s+i\s+(?:book|get|have))\b",
    re.IGNORECASE,
)
HEALTH_RE = re.compile(
    r"\b(?:medical|medicine|medication|vet|vets|veterinary|veterinarian|"
    r"skin\s+infection|infection|rash|rashes|itching|itchy|allergy|allergies|"
    r"wound|wounds|lump|lumps|vomit|vomiting|diarrh(?:ea|oea)|unwell|sick|"
    r"vaccin(?:e|es|ation)|parasite|parasites|tick\s+fever|ear\s+infection|"
    r"eye\s+infection|disease|diagnos(?:is|e))\b",
    re.IGNORECASE,
)
PAYMENT_RE = re.compile(
    r"\b(?:pay|payment|payments|deposit|deposits|advance|instalment|installment|"
    r"balance|upi|gpay|google\s+pay|phonepe|card\s+payment|cheque|check|cash|"
    r"online\s+payment)\b",
    re.IGNORECASE,
)
POLICY_RE = re.compile(
    r"\b(?:cancel|cancellation|reschedule|rescheduling|refund|refunds|terms|"
    r"conditions|policy|policies|no[\s-]?show|running\s+late|late\s+arrival|"
    r"guarantee)\b",
    re.IGNORECASE,
)
# Promotional language only. A plain "do you offer dog grooming?" is a service
# question, not an offer enquiry.
OFFERS_RE = re.compile(
    r"\b(?:any\s+offers?|current\s+offers?|special\s+offers?|offer\s+(?:on|for)|"
    r"deal|deals|discount|discounts|promotion|promotions|coupon|coupons|"
    r"combo|combos|introductory)\b",
    re.IGNORECASE,
)
PRICING_RE = re.compile(
    r"\b(?:price|prices|pricing|cost|costs|charge|charges|rate|rates|fees?|"
    r"quote|quotes|how\s+much|kitna)\b",
    re.IGNORECASE,
)
PACKAGE_RE = re.compile(
    r"\b(?:package|packages|service|services|session|sessions|inclusions?|"
    r"what'?s\s+included)\b",
    re.IGNORECASE,
)

# A budget is customer-provided information. Capture it without assuming a
# currency: an explicit symbol is recorded, otherwise the currency is "unclear".
BUDGET_RE = re.compile(
    r"(?:budget|around|under|within|upto|up\s+to|spend)\b"
    r"(?:\s+(?:of|is|about|around|approximately|roughly|near|at|under|within|"
    r"upto|up\s+to|less\s+than))?\s*"
    r"(?P<symbol>£|gbp|\$|usd|€|eur|₹|rs\.?|inr)?\s*"
    r"(?P<amount>\d{1,3}(?:,\d{1,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<suffix>k|thousand)?\b",
    re.IGNORECASE,
)

# An explicit currency figure stated by the customer is also their own
# information, even when they did not use the word "budget".
EXPLICIT_AMOUNT_RE = re.compile(
    r"(?P<symbol>£|gbp|\$|usd|€|eur|₹|rs\.?|inr)\s*"
    r"(?P<amount>\d{1,3}(?:,\d{1,3})+(?:\.\d+)?|\d+(?:\.\d+)?)\s*"
    r"(?P<suffix>k|thousand)?\b",
    re.IGNORECASE,
)

CLOCK_RE = re.compile(
    r"\b(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<period>am|pm)\b"
    r"|\b(?P<hour24>\d{1,2}):(?P<minute24>\d{2})\b",
    re.IGNORECASE,
)
PART_OF_DAY_RE = re.compile(
    r"\b(morning|afternoon|evening|noon|midday|night)\b", re.IGNORECASE
)

NAME_RE = re.compile(
    r"\b(?:my\s+name\s+is|name\s+is|this\s+is|i\s+am|i['’]m)\s+"
    r"(?P<name>[A-Z][A-Za-z'’-]{1,30}(?:\s+[A-Z][A-Za-z'’-]{1,30})?)\b"
)

OCCASIONS = (
    ("wedding", "wedding"),
    ("festival", "festival"),
    ("diwali", "Diwali"),
    ("new year", "New Year"),
    ("christmas", "Christmas"),
    ("birthday", "birthday"),
    ("summer", "summer"),
    ("winter", "winter"),
    ("monsoon", "monsoon"),
    ("photo shoot", "photo shoot"),
    ("photoshoot", "photo shoot"),
    ("show", "show"),
)

_CURRENCY_SYMBOLS = {
    "£": "£",
    "gbp": "£",
    "$": "$",
    "usd": "$",
    "€": "€",
    "eur": "€",
    "₹": "₹",
    "rs": "₹",
    "inr": "₹",
}


def _currency_symbol(raw: str | None) -> str:
    if not raw:
        return ""
    return _CURRENCY_SYMBOLS.get(raw.strip().casefold().rstrip("."), "")


def _has_any(text: str, terms: tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _term_pattern(term: str) -> str:
    """Word-boundary pattern that also accepts a simple plural."""
    return rf"\b{re.escape(term)}(?:s|es)?\b"


def _match_service(lower: str) -> str | None:
    found: list[tuple[int, str]] = []
    for term, label in SERVICES:
        match = re.search(_term_pattern(term), lower)
        if match:
            found.append((match.start(), label))
    if not found:
        return None
    ordered: list[str] = []
    for _position, label in sorted(found, key=lambda item: item[0]):
        if label not in ordered:
            ordered.append(label)
    # A specific pet service already conveys "grooming"; drop the generic label.
    if any(
        label in {"Dog grooming", "Cat grooming"} for label in ordered
    ):
        ordered = [label for label in ordered if label != "Pet grooming"]
    return ", ".join(ordered)


def extract_context(message: str) -> dict[str, Any]:
    """Extract only explicitly stated details, never assumed ones."""
    lower = message.casefold()
    context: dict[str, Any] = {}

    service = _match_service(lower)
    if service:
        context["service"] = service

    pet = next((label for term, label in PETS if re.search(_term_pattern(term), lower)), None)
    if pet:
        context["pet"] = pet

    breed = next(
        (label for term, label in BREEDS if re.search(_term_pattern(term), lower)), None
    )
    if breed:
        context["breed"] = breed

    size = next(
        (label for term, label in PET_SIZES if re.search(rf"\b{term}\b", lower)), None
    )
    if size:
        context["size"] = size

    coat = next((label for term, label in COATS if re.search(rf"\b{term}\b", lower)), None)
    if coat:
        context["coat"] = coat

    dates: list[str] = []
    for weekday in WEEKDAYS:
        if re.search(rf"\b{weekday}\b", lower):
            dates.append(weekday.title())
    if re.search(r"\btoday\b", lower):
        dates.append("today")
    if re.search(r"\bday\s+after\s+tomorrow\b", lower):
        dates.append("day after tomorrow")
    elif re.search(r"\btomorrow\b", lower):
        dates.append("tomorrow")
    for month in MONTHS:
        if re.search(rf"\b{month}\b", lower):
            dates.append(month.title())
    numeric_date = re.search(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?"
        r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?)\b",
        lower,
    )
    if numeric_date:
        dates.append(f"{numeric_date.group(1)} {numeric_date.group(2).title()}")
    relative = re.search(
        r"\b(?:this|next|coming)\s+(?:week|weekend|month|saturday|sunday)\b", lower
    )
    if relative:
        dates.append(relative.group(0))
    if re.search(r"\btonight\b", lower):
        dates.append("today")
    if dates:
        seen: list[str] = []
        for item in dates:
            if item not in seen:
                seen.append(item)
        context["date"] = ", ".join(seen)

    clock = CLOCK_RE.search(message)
    if clock:
        if clock.group("hour"):
            value = f"{clock.group('hour')}"
            if clock.group("minute"):
                value += f":{clock.group('minute')}"
            value += clock.group("period").lower()
            context["time"] = value
        else:
            context["time"] = f"{clock.group('hour24')}:{clock.group('minute24')}"
    else:
        part = PART_OF_DAY_RE.search(lower)
        if part:
            context["time"] = part.group(0).lower()

    areas = [
        (lower.find(term), label)
        for term, label in AREAS
        if re.search(rf"\b{re.escape(term)}\b", lower)
    ]
    if areas:
        ordered_areas: list[str] = []
        # Prefer the longer specific label at the same spot.
        for _position, label in sorted(
            areas, key=lambda item: (item[0], -len(item[1]))
        ):
            if label not in ordered_areas:
                ordered_areas.append(label)
        # Drop a shorter area label contained inside a longer one.
        ordered_areas = [
            label
            for label in ordered_areas
            if not any(
                label != other and label.casefold() in other.casefold()
                for other in ordered_areas
            )
        ]
        context["location"] = ", ".join(ordered_areas)

    occasion = next((label for term, label in OCCASIONS if term in lower), None)
    if occasion:
        context["occasion"] = occasion

    budget = BUDGET_RE.search(message) or EXPLICIT_AMOUNT_RE.search(message)
    if budget:
        symbol = _currency_symbol(budget.group("symbol"))
        amount = budget.group("amount")
        suffix = (budget.group("suffix") or "").lower()
        # Keep the customer's figure exactly as stated; never assume a currency.
        context["budget"] = f"{symbol}{amount}{suffix}"
        context["budget_currency"] = symbol or "unclear"

    name = NAME_RE.search(message)
    if name:
        context["name"] = name.group("name").strip()

    return context


def merge_context(
    existing: dict[str, Any], incoming: dict[str, Any]
) -> dict[str, Any]:
    merged = dict(existing or {})
    for key, value in incoming.items():
        if value:
            merged[key] = value
    return merged


def detect_intent(message: str) -> str:
    lower = message.casefold().strip()

    # Only a greeting on its own is a greeting. A greeting plus a real question
    # should reach the substantive intent instead.
    if GREETING_ONLY_RE.match(lower):
        return "greeting"
    if WEBSITE_RE.search(message):
        return "website"
    if HUMAN_ASSISTANCE_RE.search(message):
        return "human_assistance"
    if POLICY_RE.search(message):
        return "policy"
    if PAYMENT_RE.search(message):
        return "payment"
    if HEALTH_RE.search(message):
        return "health"
    if OFFERS_RE.search(message):
        return "offers"
    if HOURS_RE.search(message):
        return "hours"
    if CONTACT_RE.search(message):
        return "contact"
    if PRICING_RE.search(message):
        return "pricing"
    if APPOINTMENT_RE.search(message):
        return "appointment"
    if PACKAGE_RE.search(message):
        return "packages"
    if _match_service(lower) or _has_any(
        lower, ("service", "services", "do you do", "can you do", "offer", "arrange")
    ):
        return "services"
    if LOCATION_RE.search(message):
        return "location"
    if _has_any(
        lower, ("who are you", "what are you", "about wagger", "about the salon")
    ):
        return "about"
    if _has_any(lower, ("thank", "thanks", "shukriya")):
        return "thanks"
    return "unknown"


def next_state(current: str, intent: str) -> str:
    if intent in {"appointment", "packages", "offers", "pricing", "health"}:
        return "collecting_details"
    if intent == "unknown":
        return current or "initial"
    return "enquiring"


class WaggerHouseConversationEngine:
    """Handles one message for one browser client in temporary memory only.

    No database, file write, transcript, or backup is used in this demo.
    """

    def __init__(
        self,
        store: InMemoryConversationStore | None = None,
        provider: AIProvider | None = None,
        profile: BusinessProfile | None = None,
    ) -> None:
        self.store = store or InMemoryConversationStore()
        if provider is None:
            self.provider = create_provider()
            self.provider_status = describe_provider()
        else:
            self.provider = provider
            self.provider_status = status_for_provider(provider)
        self.profile = profile or load_knowledge()

    def handle(self, client_id: str, message: str, reset: bool = False) -> dict[str, Any]:
        if not client_id or not client_id.strip():
            raise ValueError("client_id is required")
        text = (message or "").strip()
        if not text:
            raise ValueError("message is required")

        if reset:
            self.start_new(client_id)

        conversation = self.store.get_conversation(client_id) or self.store.create_conversation(
            client_id
        )
        existing_context = conversation.get("context") or {}
        incoming_context = extract_context(text)
        merged_context = merge_context(existing_context, incoming_context)
        intent = detect_intent(text)

        # Short answers such as "next Friday" or "a medium sized dog" continue
        # the enquiry instead of starting a generic question.
        if intent in {"services", "packages"} and any(
            incoming_context.get(key)
            for key in ("date", "time", "name", "occasion", "breed", "pet", "size", "coat")
        ):
            intent = "appointment"
        if intent == "unknown" and any(
            incoming_context.get(key)
            for key in (
                "service",
                "date",
                "time",
                "location",
                "pet",
                "breed",
                "size",
                "coat",
                "occasion",
                "name",
            )
        ):
            intent = "appointment"

        state = next_state(conversation.get("state", "initial"), intent)

        self.store.add_message(client_id, "user", text)
        self.store.save_conversation(client_id, state, merged_context)

        # The current user message is already stored. Pass the stored window as-is:
        # the provider maps it to chat roles without appending it again.
        conversation_history = self.store.get_messages(
            client_id, limit=MAX_CONVERSATION_MESSAGES
        )

        error: str | None = None
        try:
            response = self.provider.generate(
                message=text,
                intent=intent,
                context=merged_context,
                profile=self.profile,
                state=state,
                history=conversation_history,
            )
            active_status = self.provider_status
        except FalseHandoffError as exc:
            # The model proposed a handoff this prototype cannot perform. Use the
            # truthful handoff text only when a person was actually requested;
            # otherwise answer the question that was asked, without the promise.
            if intent == "human_assistance":
                response = exc.safe_message
            else:
                response = self._safe_fallback_response(
                    message=text,
                    intent=intent,
                    context=merged_context,
                    state=state,
                )
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_guardrail",
                label="AI guardrail",
                message=response,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )
        except UnsafeResponseError:
            # Provide a context-aware safe fallback instead of the internal
            # guardrail message. Keep the guardrail status for diagnostics.
            response = self._safe_fallback_response(
                message=text,
                intent=intent,
                context=merged_context,
                state=state,
            )
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_guardrail",
                label="AI guardrail",
                message=response,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )
        except ProviderError as exc:
            # Never fall back to mock output and claim real AI is working.
            error = exc.safe_message
            response = error
            active_status = ProviderStatus(
                effective_mode=self.provider.mode,
                status="groq_error",
                label="AI provider error",
                message=error,
                configured=self.provider_status.configured,
                requested_mode=self.provider_status.requested_mode,
            )

        self.store.add_message(client_id, "assistant", response)

        result = {
            "client_id": client_id,
            "response": response,
            "state": state,
            "intent": intent,
            "context": merged_context,
            "provider_mode": self.provider.mode,
            "provider_status": active_status.status,
            "provider_label": active_status.label,
            "provider_message": active_status.message,
            "whatsapp_status": "disconnected",
        }
        if active_status.status == "groq_guardrail":
            result["guardrail"] = "unverified_claim"
        if error:
            result["error"] = error
        return result

    def _safe_fallback_response(
        self,
        message: str,
        intent: str,
        context: dict[str, Any],
        state: str,
    ) -> str:
        """Deterministic safe fallback when a Groq response fails validation."""
        _ = state
        lower = message.casefold()
        if any(
            phrase in lower
            for phrase in (
                "pickup",
                "pick up",
                "pick-up",
                "picked up",
                "collect my",
                "drop off",
                "drop-off",
                "doorstep",
            )
        ):
            return (
                "A third-party press listing mentions a pickup and drop option "
                "around Juhu, Versova and Lokhandwala, with other areas by prior "
                "arrangement, but Wagger House does not publish these terms "
                "itself. Please confirm coverage, timings and any charges "
                "directly with Wagger House on +91 99303 23854."
            )
        if intent == "pricing":
            return (
                "No grooming prices are published on the reviewed Instagram "
                "profile or directory listings, and this demonstration cannot "
                "quote or confirm a price. Wagger House quotes rates directly; "
                "you can ask on +91 99303 23854."
            )
        if intent == "hours":
            return (
                "No opening hours are published for Wagger House, so I cannot "
                "confirm timings here. Please call or WhatsApp +91 99303 23854 "
                "to check before visiting."
            )
        budget = context.get("budget")
        budget_currency = context.get("budget_currency", "unclear")
        name = context.get("name")
        service = context.get("service")
        pet = context.get("pet")
        breed = context.get("breed")
        size = context.get("size")
        coat = context.get("coat")
        date = context.get("date")
        time = context.get("time")
        location = context.get("location")
        occasion = context.get("occasion")

        parts: list[str] = []
        if pet:
            parts.append(f"a {pet}")
        if breed:
            parts.append(f"{breed}")
        if size:
            parts.append(f"a {size} pet")
        if coat:
            parts.append(f"a {coat}")
        if service:
            parts.append(f"{service}")
        if date:
            parts.append(f"{date}")
        if time:
            parts.append(f"{time}")
        if location:
            parts.append(f"in {location}")
        if occasion:
            parts.append(f"{occasion} occasion")

        if budget:
            if budget_currency == "unclear":
                base = "Thanks for sharing your budget. Which currency should I read that in?"
            else:
                base = f"Thanks! I've noted your budget of {budget}."
        elif parts:
            base = "Thanks for those details."
        else:
            base = "Thanks for your message."

        if name:
            base = f"Thanks, {name}. " + base.removeprefix("Thanks for those details. ").removeprefix("Thanks for your message. ")

        if parts:
            base += f" I've recorded: {', '.join(parts)}."

        base += (
            " I can use this to shape the grooming enquiry, but I can't check "
            "appointment availability, confirm a slot, price or payment here."
        )

        if not (budget and budget_currency == "unclear"):
            missing = []
            if not service:
                missing.append("which grooming service you want")
            if not pet:
                missing.append("whether it's for a dog or a cat")
            if not date:
                missing.append("your preferred date")
            if not location:
                missing.append("your area in Mumbai")
            if missing:
                ask = missing[0] if len(missing) == 1 else ", ".join(missing[:-1]) + " and " + missing[-1]
                base += f" If you'd like, share {ask}."

        return base

    def start_new(self, client_id: str) -> dict[str, Any]:
        self.store.reset_conversation(client_id)
        self.store.create_conversation(client_id)
        greeting = self.provider.NEW_CONVERSATION_MESSAGE
        self.store.add_message(client_id, "assistant", greeting)
        return {
            "client_id": client_id,
            "status": "started",
            "state": "initial",
            "provider_mode": self.provider.mode,
            "provider_status": self.provider_status.status,
            "provider_label": self.provider_status.label,
            "provider_message": self.provider_status.message,
            "whatsapp_status": "disconnected",
        }

    def get_history(self, client_id: str) -> dict[str, Any]:
        conversation = self.store.get_conversation(client_id) or self.store.create_conversation(
            client_id
        )
        return {
            "client_id": client_id,
            "state": conversation.get("state", "initial"),
            "context": conversation.get("context") or {},
            "messages": self.store.get_messages(client_id),
            "provider_mode": self.provider.mode,
            "provider_status": self.provider_status.status,
            "provider_label": self.provider_status.label,
            "provider_message": self.provider_status.message,
            "whatsapp_status": "disconnected",
        }