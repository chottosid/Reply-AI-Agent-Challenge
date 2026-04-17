"""Agent 1: Ingestion & Profiling — loads all raw data, builds indices, profiles users via LLM."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Optional

import pandas as pd
from bs4 import BeautifulSoup
from langfuse import observe
from openai import OpenAI

from reply_mirror.config.prompts import USER_PROFILING_PROMPT
from reply_mirror.config.settings import (
    LLM_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
)
from reply_mirror.models.data_models import (
    LocationPing,
    Message,
    Residence,
    RiskProfile,
    Transaction,
    UserProfile,
)

logger = logging.getLogger(__name__)


def _normalize_ts(ts) -> pd.Timestamp:
    """Normalize a timestamp to tz-naive UTC."""
    if isinstance(ts, pd.Timestamp):
        return ts.tz_localize(None) if ts.tzinfo else ts
    return pd.Timestamp(ts)

# Known brand names for typosquatting detection
BRAND_NAMES = {
    "amazon", "paypal", "netflix", "dhl", "chase", "apple", "google",
    "microsoft", "facebook", "instagram", "whatsapp", "twitter", "ebay",
    "spotify", "adobe", "dropbox", "linkedin", "social security", "irs",
}


class IngestionAgent:
    """Loads, parses, cleans, and indexes all raw data for downstream agents."""

    def __init__(self) -> None:
        self.users: dict[str, UserProfile] = {}  # sender_id -> UserProfile
        self.users_by_iban: dict[str, UserProfile] = {}
        self.users_by_name: dict[str, UserProfile] = {}  # lowercase full_name -> UserProfile
        self.users_by_email: dict[str, str] = {}  # email -> user_id
        self.users_by_phone: dict[str, str] = {}  # phone -> user_id
        self.transactions: list[Transaction] = []
        self.transactions_by_sender: dict[str, list[Transaction]] = {}
        self.messages: list[Message] = []
        self.messages_by_recipient: dict[str, list[Message]] = {}  # phone -> messages
        self.locations: list[LocationPing] = []
        self.locations_by_user: dict[str, list[LocationPing]] = {}

        self._llm_client: Optional[OpenAI] = None
        if OPENROUTER_API_KEY:
            self._llm_client = OpenAI(
                base_url=OPENROUTER_BASE_URL,
                api_key=OPENROUTER_API_KEY,
            )

    @observe(name="ingestion-run")
    def run(self, data_dir: str) -> None:
        """Load all data from a scenario directory."""
        data_path = Path(data_dir)
        logger.info(f"IngestionAgent: loading data from {data_path}")

        self._load_users(data_path / "users.json")
        self._load_transactions(data_path / "transactions.csv")
        self._load_sms(data_path / "sms.json")
        self._load_mails(data_path / "mails.json")
        self._load_locations(data_path / "locations.json")
        self._load_transcriptions(data_path)
        self._build_indices()

        logger.info(
            f"IngestionAgent: loaded {len(self.users)} users, "
            f"{len(self.transactions)} transactions, "
            f"{len(self.messages)} messages (incl. audio transcripts), "
            f"{len(self.locations)} locations"
        )

    def _load_users(self, path: Path) -> None:
        if not path.exists():
            logger.warning(f"users.json not found at {path}")
            return
        with open(path) as f:
            raw_users = json.load(f)
        for u in raw_users:
            residence = Residence(
                city=u["residence"]["city"],
                lat=float(u["residence"]["lat"]),
                lng=float(u["residence"]["lng"]),
            )
            profile = UserProfile(
                first_name=u["first_name"],
                last_name=u["last_name"],
                birth_year=u["birth_year"],
                salary=u["salary"],
                job=u["job"],
                iban=u["iban"],
                residence=residence,
                description=u["description"],
            )
            key = f"{profile.first_name} {profile.last_name}".lower()
            self.users_by_name[key] = profile
            self.users_by_iban[profile.iban] = profile

    def _load_transactions(self, path: Path) -> None:
        if not path.exists():
            logger.warning(f"transactions.csv not found at {path}")
            return
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            ts = _normalize_ts(pd.to_datetime(row["timestamp"]))
            txn = Transaction(
                transaction_id=str(row["transaction_id"]),
                sender_id=str(row.get("sender_id", "")),
                recipient_id=str(row.get("recipient_id", "")),
                transaction_type=str(row.get("transaction_type", "")),
                amount=float(row.get("amount", 0)),
                location=str(row.get("location", "")) if pd.notna(row.get("location")) else "",
                payment_method=str(row.get("payment_method", "")) if pd.notna(row.get("payment_method")) else "",
                sender_iban=str(row.get("sender_iban", "")) if pd.notna(row.get("sender_iban")) else "",
                recipient_iban=str(row.get("recipient_iban", "")) if pd.notna(row.get("recipient_iban")) else "",
                balance_after=float(row["balance_after"]) if pd.notna(row["balance_after"]) else 0.0,
                description=str(row.get("description", "")) if pd.notna(row.get("description")) else "",
                timestamp=ts,
                hour_of_day=ts.hour,
                day_of_week=ts.weekday(),
            )
            # Derived flags
            txn.is_salary = txn.sender_id.startswith("EMP") and "salary" in txn.description.lower()
            txn.is_rent = "rent" in txn.description.lower() or txn.recipient_id.startswith("HOME")
            if txn.balance_after > 0:
                txn.amount_pct_of_balance = txn.amount / txn.balance_after
            self.transactions.append(txn)

        self.transactions.sort(key=lambda t: t.timestamp)

    def _load_sms(self, path: Path) -> None:
        if not path.exists():
            logger.warning(f"sms.json not found at {path}")
            return
        with open(path) as f:
            raw_sms = json.load(f)
        for entry in raw_sms:
            sms_text = entry.get("sms", "")
            messages = self._parse_sms_text(sms_text)
            self.messages.extend(messages)

    def _parse_sms_text(self, sms_text: str) -> list[Message]:
        """Parse a single SMS entry which may contain a conversation thread."""
        results = []
        # Split conversation threads
        parts = sms_text.split("\n")
        # Simple single message
        if "=== SMS CONVERSATION ===" not in sms_text:
            msg = self._extract_sms_fields(sms_text)
            if msg:
                results.append(msg)
        else:
            # Multi-message conversation - parse each message pair
            current_lines = []
            in_conversation = False
            for line in parts:
                if line.startswith("From: ") and not line.startswith("From: +") and "===" not in line:
                    if current_lines and in_conversation:
                        msg = self._extract_sms_fields("\n".join(current_lines))
                        if msg:
                            results.append(msg)
                    current_lines = [line]
                    in_conversation = True
                elif in_conversation:
                    current_lines.append(line)
            if current_lines and in_conversation:
                msg = self._extract_sms_fields("\n".join(current_lines))
                if msg:
                    results.append(msg)
        return results

    def _extract_sms_fields(self, text: str) -> Optional[Message]:
        """Extract From, To, Date, Message fields from SMS text."""
        from_match = re.search(r"From:\s*(.+)", text)
        to_match = re.search(r"To:\s*(\+?\d+)", text)
        date_match = re.search(r"Date:\s*(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})", text)
        msg_match = re.search(r"Message:\s*(.+?)(?:\n|$)", text, re.DOTALL)

        if not from_match:
            return None

        sender = from_match.group(1).strip()
        recipient = to_match.group(1).strip() if to_match else ""
        timestamp = _normalize_ts(pd.to_datetime(date_match.group(1))) if date_match else pd.Timestamp.now()
        body = msg_match.group(1).strip() if msg_match else ""

        # Extract URLs
        urls = re.findall(r'https?://[^\s<>"\']+', text)

        return Message(
            msg_type="sms",
            sender=sender,
            recipient=recipient,
            timestamp=timestamp,
            body=body,
            urls=urls,
        )

    def _load_mails(self, path: Path) -> None:
        if not path.exists():
            logger.warning(f"mails.json not found at {path}")
            return
        with open(path) as f:
            raw_mails = json.load(f)
        for entry in raw_mails:
            mail_text = entry.get("mail", "")
            msg = self._parse_email(mail_text)
            if msg:
                self.messages.append(msg)

    def _parse_email(self, mail_text: str) -> Optional[Message]:
        """Parse email headers and body from raw email text."""
        from_match = re.search(r'From:\s*"?([^"<\n]+)"?\s*(?:<([^>]+)>)?', mail_text)
        to_match = re.search(r'To:\s*"?([^"<\n]+)"?\s*(?:<([^>]+)>)?', mail_text)
        subject_match = re.search(r"Subject:\s*(.+)", mail_text)
        date_match = re.search(r"Date:\s*(.+)", mail_text)

        sender_name = from_match.group(1).strip() if from_match else ""
        sender_email = from_match.group(2) if from_match and from_match.group(2) else ""
        recipient = to_match.group(2) if to_match and to_match.group(2) else (to_match.group(1).strip() if to_match else "")
        subject = subject_match.group(1).strip() if subject_match else ""
        date_str = date_match.group(1).strip() if date_match else ""

        # Parse date
        try:
            timestamp = _normalize_ts(pd.to_datetime(date_str))
        except Exception:
            timestamp = pd.Timestamp.now()

        # Extract plain text from HTML
        body = mail_text
        if "<html" in mail_text.lower():
            soup = BeautifulSoup(mail_text, "html.parser")
            body = soup.get_text(separator=" ", strip=True)

        # Extract URLs
        urls = re.findall(r'https?://[^\s<>"\']+', mail_text)

        # Extract sender domain
        sender_domain = sender_email.split("@")[1] if "@" in sender_email else ""

        return Message(
            msg_type="email",
            sender=sender_name,
            recipient=recipient,
            timestamp=timestamp,
            body=body,
            subject=subject,
            urls=urls,
            sender_domain=sender_domain,
        )

    def _load_locations(self, path: Path) -> None:
        if not path.exists():
            logger.warning(f"locations.json not found at {path}")
            return
        with open(path) as f:
            raw_locs = json.load(f)
        for loc in raw_locs:
            ping = LocationPing(
                biotag=loc["biotag"],
                timestamp=_normalize_ts(pd.to_datetime(loc["timestamp"])),
                lat=float(loc["lat"]),
                lng=float(loc["lng"]),
                city=loc.get("city", ""),
            )
            self.locations.append(ping)

    def _load_transcriptions(self, data_dir: Path) -> None:
        """Load pre-made audio transcriptions from transcribed_text.json.

        Looks for transcribed_text.json directly in the data directory.
        The JSON can be either:
          - dict mapping filename -> transcript text
          - list of objects with "file" and "transcript" (or "text") keys

        Filenames follow the pattern: YYYYMMDD_HHMMSS-speaker_name.mp3
        """
        # Primary location: data_dir/transcribed_text.json
        json_file = data_dir / "transcribed_text.json"

        if not json_file.exists():
            # Fallback: check transcribe/ subdirectory
            transcribe_dir = data_dir / "transcribe"
            if transcribe_dir.exists() and transcribe_dir.is_dir():
                for candidate in ["transcribed_text.json", "transcriptions.json"]:
                    if (transcribe_dir / candidate).exists():
                        json_file = transcribe_dir / candidate
                        break

        if not json_file.exists():
            logger.info("No transcribed_text.json found, skipping audio transcriptions")
            return

        logger.info(f"Loading audio transcriptions from {json_file}")
        with open(json_file) as f:
            data = json.load(f)

        count = 0
        if isinstance(data, dict):
            # Check for wrapped list format: {"transcripts": [{"file": ..., "text": ...}]}
            if "transcripts" in data and isinstance(data["transcripts"], list):
                for entry in data["transcripts"]:
                    filename = entry.get("file", entry.get("filename", ""))
                    text = entry.get("text", entry.get("transcript", ""))
                    if filename and text and text.strip():
                        self._create_audio_message(filename, text.strip())
                        count += 1
            else:
                # Flat dict format: filename -> transcript text
                for filename, transcript in data.items():
                    if isinstance(transcript, str) and transcript.strip():
                        self._create_audio_message(filename, transcript.strip())
                        count += 1
                    elif isinstance(transcript, dict):
                        text = transcript.get("text", transcript.get("transcript", ""))
                        if text and text.strip():
                            self._create_audio_message(filename, text.strip())
                            count += 1
        elif isinstance(data, list):
            # List format: [{"file": "...", "text": "..."}, ...]
            for entry in data:
                filename = entry.get("file", entry.get("filename", ""))
                text = entry.get("text", entry.get("transcript", ""))
                if filename and text and text.strip():
                    self._create_audio_message(filename, text.strip())
                    count += 1

        logger.info(f"Loaded {count} audio transcriptions from {json_file.name}")

    def _create_audio_message(self, filename: str, transcript: str) -> None:
        """Create a Message object from an audio transcription."""
        # Parse filename: YYYYMMDD_HHMMSS-speaker_name.mp3
        base = filename.replace(".mp3", "").replace(".wav", "")
        timestamp = pd.Timestamp.now()
        speaker_name = ""

        try:
            ts_part = base[:15]  # YYYYMMDD_HHMMSS
            timestamp = _normalize_ts(pd.to_datetime(ts_part, format="%Y%m%d_%H%M%S"))
            speaker_name = base[16:] if len(base) > 16 else ""  # after the dash
        except (ValueError, IndexError):
            pass

        # Try to match speaker name to a user
        recipient_id = ""
        if speaker_name:
            # Normalize the speaker name for matching (handle umlauts, etc.)
            name_lower = speaker_name.lower().replace("_", " ").replace("\u00f6", "o").replace("\u00e4", "a").replace("\u00fc", "u").replace("\u00df", "ss")
            for user_id, user in self.users_by_name.items():
                # Check if the speaker name contains or is contained in user full name
                user_name_norm = user_id.replace("\u00f6", "o").replace("\u00e4", "a").replace("\u00fc", "u")
                if name_lower in user_name_norm or user_name_norm in name_lower:
                    recipient_id = user.sender_id or ""
                    break
            # Also try matching by sender_id if no name match
            if not recipient_id:
                for uid, user in self.users.items():
                    full_norm = user.full_name.lower().replace("\u00f6", "o").replace("\u00e4", "a").replace("\u00fc", "u")
                    if name_lower in full_norm or full_norm in name_lower:
                        recipient_id = uid
                        break

        msg = Message(
            msg_type="audio",
            sender="",
            recipient=recipient_id,
            timestamp=timestamp,
            body=transcript,
            subject=filename,
        )
        self.messages.append(msg)

    def _build_indices(self) -> None:
        """Build lookup indices after all data is loaded."""
        # Map users to sender_ids by matching IBANs in transactions
        for txn in self.transactions:
            if txn.sender_id and txn.sender_iban:
                user = self.users_by_iban.get(txn.sender_iban)
                if user and not user.sender_id:
                    user.sender_id = txn.sender_id
                    self.users[txn.sender_id] = user

            # Also index transactions by sender
            if txn.sender_id and not txn.sender_id.startswith("EMP"):
                self.transactions_by_sender.setdefault(txn.sender_id, []).append(txn)

        # Extract user emails and phones from messages
        self._extract_user_contacts()

        # Map phone numbers to users from SMS
        for msg in self.messages:
            if msg.msg_type == "sms" and msg.recipient:
                self.messages_by_recipient.setdefault(msg.recipient, []).append(msg)

        # Index locations by user
        for loc in self.locations:
            self.locations_by_user.setdefault(loc.biotag, []).append(loc)

        # Sort locations by timestamp
        for user_id in self.locations_by_user:
            self.locations_by_user[user_id].sort(key=lambda p: p.timestamp)

        logger.info(
            f"Indices built: {len(self.users)} mapped users, "
            f"{len(self.locations_by_user)} users with location data, "
            f"{len(self.users_by_email)} emails, {len(self.users_by_phone)} phones mapped"
        )

    def _extract_user_contacts(self) -> None:
        """Extract user emails and phone numbers from messages.

        users.json doesn't include phone/email fields, so we mine them from
        message To:/From: headers and match to users by name.
        """
        # Build reverse name lookup: normalized lowercase name -> (user_id, user)
        name_to_user: dict[str, tuple[str, UserProfile]] = {}
        for user_key, user in self.users_by_name.items():
            name_to_user[user_key] = ("", user)  # sender_id not yet known
        for uid, user in self.users.items():
            key = user.full_name.lower()
            name_to_user[key] = (uid, user)

        def _match_email_to_user(email: str) -> Optional[tuple[str, UserProfile]]:
            """Match an email like 'katarina.fischer@example.com' to a user."""
            local = email.split("@")[0].lower()
            for name_key, (uid, user) in name_to_user.items():
                # Match 'first.last' pattern
                name_parts = name_key.replace("\u00f6", "o").replace("\u00e4", "a").replace("\u00fc", "u").replace("\u00df", "ss")
                local_norm = local.replace(".", " ").replace("_", " ")
                # Check if email local part contains the full name
                first_last = local.replace(".", " ").replace("_", " ").replace("\u00e9", "e").replace("\u00e8", "e")
                if first_last.strip() == name_parts.strip():
                    return (uid, user)
                # Also check first name match
                first_name = user.first_name.lower().replace("\u00f6", "o").replace("\u00e4", "a").replace("\u00fc", "u")
                if first_name in local_norm:
                    last_name = user.last_name.lower().replace("\u00f6", "o").replace("\u00e4", "a").replace("\u00fc", "u")
                    if last_name in local_norm:
                        return (uid, user)
            return None

        # Extract emails from mail To: fields
        for msg in self.messages:
            if msg.msg_type == "email" and msg.recipient:
                email = msg.recipient.strip().lower()
                if "@" in email:
                    match = _match_email_to_user(email)
                    if match:
                        uid, user = match
                        self.users_by_email[email] = uid or user.sender_id or ""
                        user.email = email

        # Extract phones from SMS To: fields
        for msg in self.messages:
            if msg.msg_type == "sms" and msg.recipient:
                phone = msg.recipient.strip()
                # Try to match phone to user by looking at message body for user's name
                if phone and phone not in self.users_by_phone:
                    body_lower = msg.body.lower()
                    for name_key, (uid, user) in name_to_user.items():
                        first_name = user.first_name.lower()
                        if first_name in body_lower and len(first_name) >= 3:
                            resolved_id = uid or user.sender_id
                            if resolved_id:
                                self.users_by_phone[phone] = resolved_id
                                user.phone_number = phone
                                break

    @observe(name="user-profiling")
    def profile_users(self) -> None:
        """Use LLM to extract risk profiles from user descriptions."""
        if not self._llm_client:
            logger.warning("No LLM client available, using regex-based profiling")
            self._regex_profile_users()
            return

        for user in self.users.values():
            if user.risk_profile:
                continue
            try:
                prompt = USER_PROFILING_PROMPT.format(description=user.description)
                response = self._llm_client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.0,
                    max_tokens=500,
                )
                content = response.choices[0].message.content.strip()
                # Strip markdown code fences if present
                content = re.sub(r"^```(?:json)?\s*", "", content)
                content = re.sub(r"\s*```$", "", content)
                profile_data = json.loads(content)
                user.risk_profile = RiskProfile(
                    phishing_vulnerability=float(profile_data.get("phishing_vulnerability", 0.0)),
                    tech_savviness=profile_data.get("tech_savviness", "medium"),
                    travel_frequency=profile_data.get("travel_frequency", "occasional"),
                    max_travel_distance_km=int(profile_data.get("max_travel_distance_km", 500)),
                    spending_style=profile_data.get("spending_style", "moderate"),
                    digital_payment_comfort=profile_data.get("digital_payment_comfort", "medium"),
                    age_group_risk=profile_data.get("age_group_risk", "normal"),
                    key_risk_factors=profile_data.get("key_risk_factors", []),
                )
                logger.debug(f"Profiled {user.full_name}: vulnerability={user.risk_profile.phishing_vulnerability}")
            except Exception as e:
                logger.warning(f"Failed to profile {user.full_name}: {e}")
                self._regex_profile_user(user)

    def _regex_profile_users(self) -> None:
        for user in self.users.values():
            if not user.risk_profile:
                self._regex_profile_user(user)

    def _regex_profile_user(self, user: UserProfile) -> None:
        """Fallback regex-based profiling when LLM is unavailable."""
        desc = user.description.lower()
        vulnerability = 0.3  # default moderate

        # Look for explicit percentages
        pct_match = re.search(r'(\d+)\s*%', user.description)
        if pct_match:
            vulnerability = int(pct_match.group(1)) / 100.0

        # Adjust based on keywords
        high_risk_keywords = ["phishing", "clicks on", "falls for", "trusts messages", "tende a fidarsi"]
        low_risk_keywords = ["careful", "prudent", "attento", "vorsichtig", "suspicious"]
        for kw in high_risk_keywords:
            if kw in desc:
                vulnerability = max(vulnerability, 0.5)
        for kw in low_risk_keywords:
            if kw in desc:
                vulnerability = min(vulnerability, 0.2)

        user.risk_profile = RiskProfile(
            phishing_vulnerability=min(vulnerability, 1.0),
            key_risk_factors=["regex-extracted"],
        )

    def get_user_for_transaction(self, txn: Transaction) -> Optional[UserProfile]:
        """Look up the user who sent a transaction."""
        return self.users.get(txn.sender_id)

    def get_user_vulnerability(self, user_id: str) -> float:
        """Get phishing vulnerability for a user."""
        user = self.users.get(user_id)
        if user and user.risk_profile:
            return user.risk_profile.phishing_vulnerability
        return 0.3  # default
