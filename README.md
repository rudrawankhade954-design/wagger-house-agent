# Wagger House AI Assistant

An isolated, WhatsApp-style conversational agent for **Wagger House**, a pet
grooming salon and spa in Juhu, Mumbai. The salon grooms dogs and cats and lists
baths, haircuts and styling, nail trimming, ear cleaning, massages, and
specialised skin and coat treatments. The listed address is KALIKA, Cross Road
No. 4, behind Juhu Club Millennium, Gulmohar Road, Juhu, Mumbai 400049.

Wagger House does not publish an official website. This build uses its public
Instagram profile (`@waggerhouse`) and public business directory listings, and
keeps provenance for every claim.

This is a **prototype demonstration**. It is not connected to the brand's live
WhatsApp, booking, payment or appointment systems, and it cannot confirm prices,
appointment slots, groomer assignments, bookings or payments.

## What it does

- Holds a natural, conversation-first chat with real conversation history.
- Answers general pet-grooming questions separately from verified business
  facts.
- Keeps replies short (normally 2-5 sentences, one follow-up question).
- Uses an in-memory conversation store only: no customer data is written to disk.
- Runs in deterministic mock mode until **Wagger House-specific** Groq values
  are configured.
- Shows provenance for every business fact in `data/knowledge/`.

## Business facts

All business-specific claims come from `data/knowledge/business.json`, with
source URLs and access dates in `data/knowledge/sources.json` and
`data/knowledge/evidence_ledger.json`. The Instagram profile and public listings
were reviewed on 2026-12-13.

Key details:

- Address: KALIKA, Cross Road No. 4, behind Juhu Club Millennium, Gulmohar Road,
  Juhu, Mumbai 400049
- Phone and WhatsApp: +91 99303 23854 (`wa.me/919930323854`)
- Instagram: `https://www.instagram.com/waggerhouse/`
- Hours: **no opening hours are published**, so the assistant asks the customer
  to call or WhatsApp before visiting
- Services: baths, haircuts and styling, nail trimming, ear cleaning, massages,
  specialised skin and coat treatments, medicated treatments, premium pet-safe
  products
- Pets: dogs and cats, with press coverage noting experience with Lhasa Apsos,
  Pekingeses, Shih Tzus and Chow Chows
- Pickup and drop: mentioned only by a third-party press listing for Juhu,
  Versova and Lokhandwala, with other areas by prior arrangement. The salon must
  confirm availability, coverage and charges.
- Prices: **no grooming prices are published**, so every rate is quoted directly
  by Wagger House
- Packages: no named packages are published; the treatments above are listed
  individually
- Payment and policy: no payment, deposit, cancellation, rescheduling or refund
  terms are published
- Booking: phone, WhatsApp or Instagram direct message; no online booking form
  is published

The assistant must not invent any price, discount, offer, availability,
appointment confirmation, groomer detail, product brand or policy, and must tell
the customer that Wagger House confirms final pricing and availability directly.

## Safety rules

- No invented prices, discounts, offers, availability, inclusions, policies,
  contact details, booking statuses, groomer credentials or callbacks.
- A customer's own budget, date and locality are treated as enquiry context,
  never as a business price or confirmation.
- If no currency is stated, the assistant asks which currency instead of
  assuming one.
- No medical, skin, parasite or vaccination advice; health questions are
  referred to a veterinarian.
- No false handoff: the assistant cannot forward an enquiry to a person.
- Provider errors are reported honestly; mock text is never substituted for a
  failed live AI response.
- Hours are never presented as known because none are published.

## Project layout

```
wagger-house-agent/
  main.py                       FastAPI app, health check, static hosting
  app/
    API/chat.py                 HTTP and WebSocket chat endpoints
    API/whatsapp.py             Disabled WhatsApp integration stub
    Core/config.py              Settings and environment handling
    Core/memory_store.py        Bounded in-memory conversation store
    Models/business.py          Provenance-labelled knowledge models
    Services/ai_provider.py     Mock and optional Groq providers, guardrails
    Services/conversation_engine.py  Intent, context and reply orchestration
    Services/knowledge.py       Knowledge loaders
  data/knowledge/               Business facts, sources and evidence ledger
  static/                       Chat interface
  Tests/                        Unit and integration tests
  render.yaml                   Render Blueprint (autoDeploy: false)
```

## Run locally

```powershell
cd wagger-house-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt -r requirements-dev.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8025
```

`.env` keeps `AI_PROVIDER_MODE=auto`, so the Groq key is used whenever it is
present. To force deterministic offline replies for a demo, set
`$env:AI_PROVIDER_MODE = "mock"` in that terminal before starting the app.

Open http://127.0.0.1:8025. Localhost is only for development; deployment
targets Render directly.

### Check whether the AI is actually connected

- The chat header shows **AI connected** when Groq is active, or
  **Mock demo mode - AI not connected** when it is not.
- `GET /health` reports `ai_provider_mode`, `provider_status` and
  `groq_configured`.
- If you see mock mode in a deployment, the server is missing `GROQ_API_KEY` or
  `GROQ_MODEL`. Add them in the Render dashboard and redeploy. The app never
  pretends mock replies are AI output.

## Run the tests

```powershell
python -m pytest -q
```

Tests never call a real AI provider and never spend API credits.

## Provider configuration

The default `AI_PROVIDER_MODE=auto` uses Groq only when **both** `GROQ_API_KEY`
and `GROQ_MODEL` are set; otherwise it stays in deterministic mock mode.

The demo Groq key is stored in the local gitignored `.env` (and in the Render
dashboard), never in the repository. For a real client, use a separate API key.

## Render deployment

See `DEPLOY_RENDER.md`. The blueprint sets `autoDeploy: false`, so no release
happens without an explicit human action.

## Limitations

- No live WhatsApp connection.
- No booking, payment or provider API access.
- No persistent customer storage.
- No official website; profile and directory content can change at any time and
  is not a live quote.
