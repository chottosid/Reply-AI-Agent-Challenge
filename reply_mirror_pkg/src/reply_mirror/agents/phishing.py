"""Agent 2: Phishing Detection — three-layer classification of SMS, emails, and audio."""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Optional

from langfuse import observe
from openai import OpenAI

from reply_mirror.agents.ingestion import IngestionAgent
from reply_mirror.config.prompts import PHISHING_CLASSIFICATION_PROMPT, VOICEMAIL_PHISHING_PROMPT
from reply_mirror.config.settings import LLM_MODEL, OPENROUTER_API_KEY, OPENROUTER_BASE_URL
from reply_mirror.models.data_models import Message, PhishingEvent
from reply_mirror.tools.url_analyzer import (
    is_phishing_sender,
    is_suspicious_url,
    score_phishing_keywords,
)

logger = logging.getLogger(__name__)


class PhishingAgent:
    """Three-layer phishing detection: rules → LLM → voicemail."""

    def __init__(self, ingestion: IngestionAgent) -> None:
        self.ingestion = ingestion
        self.phishing_events: list[PhishingEvent] = []
        self.user_threat_timelines: dict[str, list[PhishingEvent]] = {}  # user_id -> events

        self._llm_client: Optional[OpenAI] = None
        if OPENROUTER_API_KEY:
            self._llm_client = OpenAI(
                base_url=OPENROUTER_BASE_URL,
                api_key=OPENROUTER_API_KEY,
            )

    @observe(name="phishing-agent-run")
    def run(self) -> dict[str, list[PhishingEvent]]:
        """Classify all messages and build per-user threat timelines."""
        # Process audio/voicemail transcriptions first (LLM-based)
        audio_count = 0
        for msg in self.ingestion.messages:
            if msg.msg_type == "audio":
                self._classify_audio_message(msg)
                audio_count += 1
            else:
                self._classify_message(msg)

        if audio_count:
            logger.info(f"Classified {audio_count} audio/voicemail messages")

        self._build_threat_timelines()
        logger.info(
            f"PhishingAgent: found {len(self.phishing_events)} phishing events "
            f"affecting {len(self.user_threat_timelines)} users"
        )
        return self.user_threat_timelines

    def _classify_audio_message(self, msg: Message) -> None:
        """Classify an audio/voicemail transcript using LLM."""
        if not msg.body or not msg.body.strip():
            return

        # Identify the user for the prompt
        user_name = "Unknown"
        if msg.recipient:
            user = self.ingestion.users.get(msg.recipient)
            if user:
                user_name = user.full_name

        prompt = VOICEMAIL_PHISHING_PROMPT.format(
            user_name=user_name,
            timestamp=msg.timestamp.isoformat(),
            transcript=msg.body[:3000],
        )

        try:
            response = self._llm_client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=300,
            )
            content = response.choices[0].message.content.strip()
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
            result = json.loads(content)

            classification = result.get("classification", "LEGITIMATE").upper()
            msg.is_phishing = classification == "PHISHING"
            msg.phishing_confidence = float(result.get("confidence", 0.5))
            msg.phishing_technique = result.get("technique_used", "")
            targeted_brand = result.get("targeted_brand", "none")

            if msg.is_phishing and targeted_brand and targeted_brand != "none":
                msg.phishing_technique = f"{msg.phishing_technique} (brand: {targeted_brand})"

        except Exception as e:
            logger.warning(f"LLM voicemail classification failed: {e}")
            msg.is_phishing = False
            msg.phishing_confidence = 0.0

        if msg.is_phishing:
            self._record_phishing_event(msg)

    def _classify_message(self, msg: Message) -> None:
        """Apply three-layer phishing detection to a single message."""
        # Layer 1: Rule-based fast path
        is_phish, technique, confidence = self._rule_based_classify(msg)

        if is_phish and confidence >= 0.7:
            msg.is_phishing = True
            msg.phishing_confidence = confidence
            msg.phishing_technique = technique
        elif not is_phish and confidence == 0.0:
            # No suspicious signals at all — likely legitimate
            msg.is_phishing = False
            msg.phishing_confidence = 0.0
        else:
            # Layer 2: Ambiguous — use LLM
            if self._llm_client:
                self._llm_classify(msg)
            else:
                msg.is_phishing = is_phish
                msg.phishing_confidence = confidence
                msg.phishing_technique = technique

        # Record phishing events for flagged messages
        if msg.is_phishing:
            self._record_phishing_event(msg)

    def _rule_based_classify(self, msg: Message) -> tuple[bool, str, float]:
        """Rule-based phishing detection. Returns (is_phishing, technique, confidence)."""
        scores = []

        # Check URLs
        for url in msg.urls:
            is_suspicious, reason, conf = is_suspicious_url(url)
            if is_suspicious:
                scores.append((conf, f"url:{reason}"))

        # Check sender-URL mismatch
        is_phish, technique, conf = is_phishing_sender(msg.sender, msg.urls)
        if is_phish:
            scores.append((conf, f"sender:{technique}"))

        # Check content keywords
        full_text = f"{msg.subject} {msg.body}" if msg.subject else msg.body
        kw_score, matched = score_phishing_keywords(full_text)
        if kw_score > 0:
            scores.append((kw_score, f"keywords:{','.join(matched[:3])}"))

        if not scores:
            return False, "", 0.0

        best_conf = max(s[0] for s in scores)
        best_technique = max(scores, key=lambda s: s[0])[1]
        return True, best_technique, best_conf

    def _llm_classify(self, msg: Message) -> None:
        """LLM-based phishing classification for ambiguous messages."""
        if not self._llm_client:
            return

        full_text = msg.body
        if msg.subject:
            full_text = f"Subject: {msg.subject}\n\n{full_text}"

        urls_str = ", ".join(msg.urls[:5]) if msg.urls else "none"

        prompt = PHISHING_CLASSIFICATION_PROMPT.format(
            msg_type=msg.msg_type,
            message_text=full_text[:2000],
            urls=urls_str,
        )

        try:
            response = self._llm_client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=300,
            )
            content = response.choices[0].message.content.strip()
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
            result = json.loads(content)

            classification = result.get("classification", "LEGITIMATE").upper()
            msg.is_phishing = classification == "PHISHING"
            msg.phishing_confidence = float(result.get("confidence", 0.5))
            msg.phishing_technique = result.get("technique_used", "")
            targeted_brand = result.get("targeted_brand", "none")

            if msg.is_phishing and targeted_brand and targeted_brand != "none":
                msg.phishing_technique = f"{msg.phishing_technique} (brand: {targeted_brand})"

        except Exception as e:
            logger.warning(f"LLM phishing classification failed: {e}")
            msg.is_phishing = False
            msg.phishing_confidence = 0.0

    def _record_phishing_event(self, msg: Message) -> None:
        """Record a phishing event and try to link it to a specific user."""
        # Try to find which user this message was sent to
        user_id = self._identify_target_user(msg)

        event = PhishingEvent(
            user_id=user_id,
            timestamp=msg.timestamp,
            severity=msg.phishing_confidence,
            source_type=msg.msg_type,
            technique=msg.phishing_technique,
            targeted_brand="",
            confidence=msg.phishing_confidence,
        )
        self.phishing_events.append(event)

    def _identify_target_user(self, msg: Message) -> str:
        """Try to identify which user was targeted by this phishing message."""
        # Strategy 1: Match recipient phone number via ingestion lookup
        if msg.recipient and msg.msg_type == "sms":
            phone = msg.recipient.strip()
            user_id = self.ingestion.users_by_phone.get(phone)
            if user_id:
                return user_id

        # Strategy 2: Match recipient email via ingestion lookup
        if msg.recipient and "@" in msg.recipient:
            email = msg.recipient.strip().lower()
            user_id = self.ingestion.users_by_email.get(email)
            if user_id:
                return user_id

        # Strategy 3: Match name in message body to user
        body_lower = msg.body.lower()
        best_match = ""
        best_match_len = 0
        for user_id, user in self.ingestion.users.items():
            first_name = user.first_name.lower()
            if first_name in body_lower and len(first_name) > best_match_len:
                best_match = user_id
                best_match_len = len(first_name)

        if best_match:
            return best_match

        # Strategy 4: IBAN matching from message body
        for user_id, user in self.ingestion.users.items():
            if user.iban and user.iban in msg.body:
                return user_id

        return ""

    def _build_threat_timelines(self) -> None:
        """Build per-user threat timelines from phishing events."""
        for event in self.phishing_events:
            if event.user_id:
                self.user_threat_timelines.setdefault(event.user_id, []).append(event)

        # Sort each user's timeline by timestamp
        for user_id in self.user_threat_timelines:
            self.user_threat_timelines[user_id].sort(key=lambda e: e.timestamp)

    def get_threat_level(self, user_id: str, at_time=None) -> float:
        """Get the phishing threat level for a user at a given time.

        Uses exponential decay (half-life = 5 days) with cumulative scoring.
        Multiple phishing events in a short window compound rather than
        only taking the maximum.
        """
        events = self.user_threat_timelines.get(user_id, [])
        if not events:
            return 0.0

        if at_time is None:
            # Return max threat level ever
            return max(e.severity for e in events)

        # Calculate cumulative decayed threat at the given time
        from reply_mirror.config.settings import THREAT_WINDOW_DAYS

        total_threat = 0.0
        for event in events:
            days_since = (at_time - event.timestamp).days
            if 0 <= days_since <= THREAT_WINDOW_DAYS:
                # Exponential decay: half-life = 5 days
                decay_factor = math.exp(-0.693 * days_since / 5.0)
                threat = event.severity * decay_factor
                total_threat += threat

        return min(total_threat, 1.0)

    def was_user_phished_before(self, user_id: str, timestamp) -> tuple[bool, float, list[str]]:
        """Check if user was phished before a given timestamp.

        Returns (was_phished, max_severity, techniques).
        """
        events = self.user_threat_timelines.get(user_id, [])
        relevant = [e for e in events if e.timestamp < timestamp]
        if not relevant:
            return False, 0.0, []

        max_severity = max(e.severity for e in relevant)
        techniques = list(set(e.technique for e in relevant if e.technique))
        return True, max_severity, techniques
