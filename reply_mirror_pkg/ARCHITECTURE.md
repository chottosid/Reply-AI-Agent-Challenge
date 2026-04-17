# Reply Mirror — System Architecture

## Overview

Multi-agent fraud detection system for the Reply Mirror AI Agent Challenge (year 2087 scenario). Takes financial transactions, SMS/email messages, GPS locations, and user profiles as input. Outputs a list of fraudulent transaction IDs via a 7-agent pipeline with LLM-powered reasoning.

**LLM:** `deepseek/deepseek-v3.2:exacto` via OpenRouter
**Observability:** Langfuse at `https://challenges.reply.com/langfuse`

---

## Project Structure

```
reply_mirror_pkg/
├── .env                            # API keys (OpenRouter, Langfuse)
├── pyproject.toml                  # Dependencies, build config (hatchling)
└── src/reply_mirror/
    ├── main.py                     # Entry point, CLI, pipeline orchestration
    ├── config/
    │   ├── settings.py             # Constants, thresholds, API config
    │   └── prompts.py              # LLM prompt templates (4 prompts)
    ├── models/
    │   └── data_models.py          # 9 dataclasses
    ├── agents/
    │   ├── ingestion.py            # Agent 1: Data loading + user profiling
    │   ├── transaction.py          # Agent 3: Anomaly scoring
    │   ├── phishing.py             # Agent 2: Phishing detection
    │   ├── cross_correlation.py    # Agent 5: Phishing→transaction linking
    │   ├── geolocation.py          # Agent 4: GPS verification
    │   ├── network.py              # Agent 6: Graph analysis
    │   └── orchestrator.py         # Agent 7: Final decision + output
    └── tools/
        ├── url_analyzer.py         # Typosquatting, phishing keywords
        └── geo_tools.py            # Distance, interpolation, scoring
```

---

## Data Models (`models/data_models.py`)

| Class | Purpose | Key Fields |
|-------|---------|------------|
| `Residence` | User location | city, lat, lng |
| `RiskProfile` | LLM-extracted risk | phishing_vulnerability (0-1), tech_savviness, travel_frequency, key_risk_factors |
| `UserProfile` | Full user record | name, birth_year, salary, job, iban, residence, description, sender_id, risk_profile |
| `Transaction` | Financial transaction | transaction_id, sender_id, recipient_id, type, amount, location, payment_method, balance_after, timestamp + derived: hour_of_day, is_salary, is_rent |
| `Message` | SMS or Email | msg_type, sender, recipient, timestamp, body, urls, sender_domain, is_phishing, phishing_confidence |
| `LocationPing` | GPS data point | biotag (user ID), timestamp, lat, lng, city |
| `PhishingEvent` | Phishing exposure | user_id, timestamp, severity, source_type, technique, targeted_brand |
| `TransactionEvidence` | Aggregated scores per txn | anomaly_score, phishing_risk, cross_correlation_score, geo_score, network_score, fraud_score, is_flagged |
| `UserBaseline` | Per-user behavioral stats | avg_amount, std_amount, typical_hours, known_recipients, monthly_salary, balance_trend |

---

## Agent Pipeline

Agents execute in this order. Each reads from shared data structures maintained by the IngestionAgent and writes scores into `TransactionEvidence` objects.

```
                    ┌──────────────────────────┐
                    │   RAW DATA (per level)    │
                    │ users.json                │
                    │ transactions.csv           │
                    │ sms.json  mails.json       │
                    │ locations.json             │
                    │ transcribed_text.json (optional) │
                    └────────────┬─────────────┘
                                 │
                    ┌────────────▼─────────────┐
                    │  AGENT 1: INGESTION       │
                    │  Parse all data            │
                    │  LLM: extract risk profiles │
                    │  Build lookup indices       │
                    └────────────┬─────────────┘
                                 │
            ┌────────────────────┼────────────────────┐
            │                    │                     │
┌───────────▼──────────┐ ┌──────▼───────────┐ ┌──────▼──────────┐
│ AGENT 2: PHISHING     │ │ AGENT 3: TRANSACT. │ │ AGENT 4: GEOLOC.│
│ 3-layer detection     │ │ Per-user baselines │ │ GPS↔txn check   │
│ Rules → LLM → audio   │ │ 6 anomaly signals  │ │ Distance scoring │
│ Output: threat timelines│ Output: anomaly_score│ Output: geo_score│
└───────────┬──────────┘ └──────┬───────────┘ └──────┬──────────┘
            │                    │                     │
            └────────────────────┼────────────────────┘
                                 │
                    ┌────────────▼─────────────┐
                    │  AGENT 5: CROSS-CORRELATION│
                    │  Phishing → txn linking    │
                    │  Time-windowed risk        │
                    │  Output: cross_corr_score  │
                    └────────────┬─────────────┘
                                 │
                    ┌────────────▼─────────────┐
                    │  AGENT 6: NETWORK          │
                    │  Transaction graph (NX)    │
                    │  Recipient clustering      │
                    │  Output: network_score     │
                    └────────────┬─────────────┘
                                 │
                    ┌────────────▼─────────────┐
                    │  AGENT 7: ORCHESTRATOR     │
                    │  Weighted composite score  │
                    │  LLM borderline review     │
                    │  Adaptive threshold        │
                    │  Output: fraudulent_ids.txt │
                    └──────────────────────────┘
```

### Agent 1: Ingestion (`agents/ingestion.py`)

**What it does:** Loads all raw data files (including audio transcriptions), parses them into structured objects, builds lookup indices, and extracts user risk profiles via LLM.

**Key methods:**
- `run(data_dir)` — Loads users.json, transactions.csv, sms.json, mails.json, locations.json, and audio transcriptions from transcribe/
- `profile_users()` — Calls LLM for each user's description → structured RiskProfile
- `_regex_profile_user()` — Fallback: extracts phishing vulnerability % from text via regex
- `_build_indices()` — Maps: IBAN→user, sender_id→user, user→transactions, user→locations, phone→messages
- `_normalize_ts()` — Strips timezone info from all timestamps for consistent comparison

**LLM usage:** One call per user with `USER_PROFILING_PROMPT`. Extracts phishing_vulnerability, tech_savviness, travel_frequency, etc. as JSON.

**Timestamp handling:** All timestamps normalized to tz-naive via `_normalize_ts()` to avoid pandas tz-naive/tz-aware comparison errors.

### Agent 2: Phishing Detection (`agents/phishing.py`)

**What it does:** Classifies every SMS, email, and audio/voicemail as phishing or legitimate. Builds per-user threat timelines.

**Three-layer detection:**

1. **Rules (fast path, SMS/email only):**
   - URL typosquatting via `tools/url_analyzer.py`: normalizes `0→o`, `1→l`, `3→e`, checks against brand list
   - Sender-URL domain mismatch detection
   - Phishing keyword scoring: urgency (+0.15), prize (+0.20), credentials (+0.25)
   - Auto-classifies if confidence >= 0.7

2. **LLM (ambiguous SMS/email + all audio):**
   - For SMS/email messages not clearly classified by rules
   - For audio/voicemail transcripts: always uses LLM (no rule-based layer)
   - SMS/email: `PHISHING_CLASSIFICATION_PROMPT`; Audio: `VOICEMAIL_PHISHING_PROMPT`
   - Returns {classification, confidence, technique, targeted_brand}
   - Model: `deepseek/deepseek-v3.2:exacto`

3. **Audio/voicemail pipeline:**
   - Transcriptions loaded from `{data_dir}/transcribe/transcriptions.json` (pre-made, external transcription)
   - JSON format: dict mapping `filename.mp3` → transcript text (also supports list-of-objects format)
   - Filenames parsed for timestamp (`YYYYMMDD_HHMMSS`) and speaker name
   - Speaker name matched to users via normalized name comparison (handles umlauts, underscores)
   - Creates `Message(msg_type="audio")` objects that feed into phishing classification
   - Produces `PhishingEvent(source_type="audio")` entries in threat timelines

**Output:** `user_threat_timelines: dict[str, list[PhishingEvent]]` — per-user phishing exposure timeline with severity scores.

**Threat decay:** `get_threat_level(user_id, at_time)` — exponential decay with 3-day half-life over 14-day window (`THREAT_WINDOW_DAYS`). A phishing event 3 days ago carries 50% weight; 6 days → 25%; 13 days → ~2%.

### Agent 3: Transaction Anomaly (`agents/transaction.py`)

**What it does:** Builds per-user behavioral baselines, then scores every transaction against 8 anomaly signals.

**Baseline construction (`_build_baselines`):**
For each user with transactions:
- Amount stats: mean, std, median, P95 (overall and per transaction type)
- Timing: top 80% of activity hours = "typical", rest = "atypical"
- Frequency: transactions per day/week
- Known recipients and payment methods
- Financial patterns: monthly salary (from EMP→user transfers), rent (user→HOME)
- Balance trajectory: linear regression slope

**Eight anomaly signals:**

| Signal | Method | Scoring |
|--------|--------|---------|
| Amount | Z-score against per-type baseline | `z / 4.0` if `z > 2.0` |
| Timing | Atypical hour check | 0.5 nighttime, 0.2 other atypical |
| Recipient novelty | First-time recipient | 0.8 if new + large, 0.4 if just new |
| Velocity | Count in last 24h vs daily rate | Linear scale if > 5x normal |
| Method mismatch | Unknown payment method | 0.5 binary |
| Balance deviation | Unexpectedly low balance | 0.8 if <= 0, 0.5 if < 10% salary |
| Round amount | Structuring indicator | 0.3 if round 500/1000 multiples |
| Burst detection | N transactions in 1h window | `count / 10` if > 3x hourly rate |

**Signal combination:** Weighted blend of max signal and average, with co-occurrence boost: `0.6 * max + 0.4 * avg * (1 + 0.2 * log1p(n_above_threshold))` — capped at 1.0. Multiple moderate signals are highly diagnostic in fraud.

**Legitimate filter:** Only suppresses salary (from verified EMP sender) and rent (to HOME/RENT recipient). First-time "salary" from unknown senders are NOT suppressed.

### Agent 4: Geolocation (`agents/geolocation.py`)

**What it does:** Cross-references transaction locations with user GPS history.

**Method:**
1. Find GPS pings bracketing the transaction timestamp
2. Linearly interpolate user position at transaction time
3. For in-person payments/withdrawals: compare transaction location to interpolated position
4. For e-commerce/transfers: check if user is far from home city

**Scoring (distance-based):**

| Distance | Score |
|----------|-------|
| < 5 km | 0.0 (consistent) |
| 5-50 km | 0.0-0.3 (linear) |
| 50-200 km | 0.3-0.6 (linear) |
| > 200 km | 0.6-1.0 (logarithmic) |

**Location geocoding:** Extracts city name from location string (part before ` - `), matches against known user cities. Returns `None` for unknown cities instead of guessing wrong coordinates.

**Dependencies:** `tools/geo_tools.py` — `interpolate_position()`, `compute_distance_km()`, `score_location_consistency()`

### Agent 5: Cross-Correlation (`agents/cross_correlation.py`)

**What it does:** Links phishing exposure to transaction anomalies. This is the key accuracy multiplier.

**Core logic:**
```python
for each transaction T by user U at time T_time:
    phishing_events = phishing_agent.get_events_for_user(U)
    for each event P where T_time > P.timestamp:
        threat_level = phishing_agent.get_threat_level(U, T_time)  # exponential decay
        vulnerability = ingestion.get_user_vulnerability(U)
        phishing_risk = threat_level * vulnerability
        # Additive-dominant: floors at 60% of phishing_risk even when anomaly is low
        cross_score = phishing_risk * (0.6 + 0.4 * anomaly_score)
```

**Boost:** If phishing used credential theft AND transaction is a suspicious outflow (transfer > 500 or e-commerce > 200), multiply cross_score by 1.5.

### Agent 6: Network (`agents/network.py`)

**What it does:** Builds a directed weighted transaction graph and detects suspicious patterns.

**Graph (NetworkX DiGraph):**
- Nodes: users (sender_ids) + entities (recipient_ids)
- Edges: transactions with weight=cumulative amount, count, first_seen timestamp

**Recipient analysis (`_analyze_recipients`):**
- Dataset-relative threshold: flags recipients receiving from `> max(3, 30% of unique senders)` — works on all dataset sizes
- Flags recipients with high average amounts at unknown entities
- Flags recipients with sudden high-volume appearance

**Fan-out detection (`_detect_fan_out`):**
- Detects users sending to > 3 new recipients within a 24h window
- Score = `min(new_count / 5, 1.0)` — catches structuring/money-mule patterns

**Chain detection (`_detect_chains`):**
- Detects A→B→C layering within 24h where B has low degree (pass-through entity)
- Score = 0.5 per chain transaction, capped at 1.0

**Transaction scoring:** Max of: recipient anomaly × 0.7, fraud contagion (recipient score × 0.3), fan-out score, chain score, plus first-interaction bonus.

### Agent 7: Orchestrator (`agents/orchestrator.py`)

**What it does:** Aggregates all agent evidence, produces final fraud list.

**Step 1 — Composite scoring:**
```python
fraud_score = 0.35 * cross_correlation_score
            + 0.30 * anomaly_score
            + 0.15 * geo_score (or 0.0 if None)
            + 0.10 * network_score
            + 0.10 * phishing_risk
```
Boost: if cross_correlation > 0.5 AND anomaly > 0.5, multiply by 1.3.

**Step 2 — Adaptive classification:**
- Dynamic threshold: `median + 2.0 * MAD` of non-zero fraud scores (robust to skew from near-zero scores)
- Target: flag top `EXPECTED_FRAUD_RATE` (10%) by score
- Combines: flag if above threshold OR in top-10% by rank
- Excludes: score = 0 or "legitimate_pattern" flagged transactions

**Step 3 — LLM borderline review:**
- For transactions with 0.3 < fraud_score < 0.7 that weren't auto-flagged
- Sends full evidence context to LLM with `BORDERLINE_TRANSACTION_PROMPT`
- Caps at 50 LLM calls per run
- LLM told: "asymmetric costs — when in doubt, lean toward flagging"

**Step 4 — Output:**
- Validates: at least 1 flagged, not all flagged, all IDs exist in input
- Writes one transaction ID per line to the output file

---

## Tools

### URL Analyzer (`tools/url_analyzer.py`)

| Function | Purpose |
|----------|---------|
| `normalize_domain()` | Undoes typosquatting substitutions: `0→o, 1→l, 3→e, 5→s, 7→t` |
| `extract_domain()` | Extracts domain from URL via urlparse |
| `is_typosquatting()` | Normalizes domain, checks against BRAND_NAMES set, excludes LEGITIMATE_DOMAINS |
| `is_suspicious_url()` | Checks: typosquatting (0.9), suspicious patterns like `*-secure-*.com` (0.85), IP domains (0.7) |
| `is_phishing_sender()` | Detects sender-URL mismatch when sender claims a brand |
| `score_phishing_keywords()` | Scores urgency (+0.15), prize (+0.20), credential (+0.25) keywords |

### Geo Tools (`tools/geo_tools.py`)

| Function | Purpose |
|----------|---------|
| `interpolate_position()` | Linear interpolation of GPS position at target time from sorted pings |
| `compute_distance_km()` | Geodesic (Haversine) distance via geopy |
| `detect_impossible_travel()` | Flags consecutive pings with implied speed > 1000 km/h |
| `score_location_consistency()` | Distance → 0-1 anomaly score with tiered thresholds |

---

## Configuration (`config/settings.py`)

| Constant | Value | Purpose |
|----------|-------|---------|
| `LLM_MODEL` | `deepseek/deepseek-v3.2:exacto` | OpenRouter model for all LLM calls |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | API endpoint |
| `THREAT_WINDOW_DAYS` | 14 | Days a user stays at elevated risk after phishing |
| `FRAUD_THRESHOLD_HIGH` | 0.8 | Auto-flag threshold |
| `FRAUD_THRESHOLD_LOW` | 0.4 | Auto-clear threshold |
| `EXPECTED_FRAUD_RATE` | 0.10 | Target 10% fraud rate |
| `GEO_DISTANCE_TRUSTED` | 5.0 km | Below = consistent |
| `GEO_DISTANCE_SUSPICIOUS` | 50.0 km | Above = suspicious |
| `GEO_DISTANCE_VERY_SUSPICIOUS` | 200.0 km | Above = very suspicious |

---

## LLM Prompts (`config/prompts.py`)

| Prompt | Used by | Purpose |
|--------|---------|---------|
| `USER_PROFILING_PROMPT` | IngestionAgent | Extract structured risk profile from multilingual user description → JSON |
| `PHISHING_CLASSIFICATION_PROMPT` | PhishingAgent | Classify message as PHISHING/LEGITIMATE with technique and brand |
| `VOICEMAIL_PHISHING_PROMPT` | PhishingAgent (placeholder) | Analyze voicemail transcript for phishing |
| `BORDERLINE_TRANSACTION_PROMPT` | OrchestratorAgent | Final fraud/legitimate decision with all evidence context |

---

## Tech Stack

| Component | Library | Version |
|-----------|---------|---------|
| LLM client | `openai` (pointed at OpenRouter) | >=1.30.0 |
| Observability | `langfuse` | >=2.0.0 |
| Data | `pandas`, `numpy` | >=2.2, >=1.26 |
| HTML parsing | `beautifulsoup4` | >=4.12.0 |
| Geospatial | `geopy` | >=2.4.0 |
| Graph | `networkx` | >=3.2.0 |
| URL parsing | `tldextract` | >=5.1.0 |
| Statistics | `scipy` | >=1.12.0 |
| Env vars | `python-dotenv` | >=1.0.0 |

---

## How to Run

```bash
cd /home/swarup/Downloads/ReplyMain/reply_mirror_pkg

# With LLM (full power)
uv run python -m reply_mirror.main "../<scenario-dir>" -o output/results.txt

# Without LLM (rules only, faster)
uv run python -m reply_mirror.main "../<scenario-dir>" -o output/results.txt --no-llm

# Verbose logging
uv run python -m reply_mirror.main "../<scenario-dir>" -o output/results.txt -v
```

---

## Run Results (as of 2026-04-16)

| Scenario | Users | Transactions | Messages | Locations | Flagged | Rate | Runtime |
|----------|-------|-------------|----------|-----------|---------|------|---------|
| The Truman Show | 3 | 80 | 239 | 829 | 8 | 10.0% | ~1.5 min |
| Brave New World | 7 | 522 | 560 | 1,917 | 84 | 16.1% | ~3 min |
| Deus Ex | 12 | 2,017 | 963 | 3,263 | 249 | 12.3% | ~4 min |

---

## Known Limitations

1. **Audio transcriptions require external setup** — `transcribed_text.json` must be provided in the dataset directory; if absent, audio voicemails are skipped silently
2. **Scoring weights are still ad-hoc** — composite weights in orchestrator are heuristic, not statistically grounded
3. **User mapping limited to IBAN matching** — some users in the data may not have matching transactions
4. **Geo geocoding is limited** — only matches against known user cities; unknown cities produce no geo score
