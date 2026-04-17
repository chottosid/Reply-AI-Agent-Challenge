"""Data models for the Reply Mirror fraud detection system."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class Residence:
    city: str
    lat: float
    lng: float


@dataclass
class RiskProfile:
    """LLM-extracted behavioral risk profile from user description."""
    phishing_vulnerability: float = 0.0  # 0.0-1.0
    tech_savviness: str = "medium"  # low/medium/high
    travel_frequency: str = "occasional"  # rare/occasional/frequent
    max_travel_distance_km: int = 500
    spending_style: str = "moderate"  # frugal/moderate/generous
    digital_payment_comfort: str = "medium"  # low/medium/high
    age_group_risk: str = "normal"  # vulnerable/normal/low-risk
    key_risk_factors: list[str] = field(default_factory=list)


@dataclass
class UserProfile:
    first_name: str
    last_name: str
    birth_year: int
    salary: int
    job: str
    iban: str
    residence: Residence
    description: str
    sender_id: str = ""
    phone_number: str = ""
    email: str = ""
    risk_profile: Optional[RiskProfile] = None

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}"

    @property
    def age(self) -> int:
        return 2087 - self.birth_year


@dataclass
class Transaction:
    transaction_id: str
    sender_id: str
    recipient_id: str
    transaction_type: str  # transfer, e-commerce, in-person payment, withdrawal, direct debit
    amount: float
    location: str
    payment_method: str
    sender_iban: str
    recipient_iban: str
    balance_after: float
    description: str
    timestamp: datetime

    # Derived features (computed during ingestion)
    hour_of_day: int = 0
    day_of_week: int = 0
    amount_pct_of_balance: float = 0.0
    is_salary: bool = False
    is_rent: bool = False

    @property
    def is_nighttime(self) -> bool:
        return self.hour_of_day >= 23 or self.hour_of_day < 5

    @property
    def has_location(self) -> bool:
        return bool(self.location and self.location.strip())


@dataclass
class Message:
    """SMS, Email, or Audio/voicemail message."""
    msg_type: str  # "sms", "email", or "audio"
    sender: str
    recipient: str
    timestamp: datetime
    body: str
    subject: str = ""
    urls: list[str] = field(default_factory=list)
    sender_domain: str = ""
    is_phishing: Optional[bool] = None
    phishing_confidence: float = 0.0
    phishing_technique: str = ""
    targeted_user_id: str = ""


@dataclass
class LocationPing:
    biotag: str  # user ID
    timestamp: datetime
    lat: float
    lng: float
    city: str


@dataclass
class PhishingEvent:
    """A phishing exposure event for a specific user."""
    user_id: str
    timestamp: datetime
    severity: float  # 0.0-1.0
    source_type: str  # "sms", "email", "audio"
    technique: str
    targeted_brand: str
    confidence: float = 1.0


@dataclass
class TransactionEvidence:
    """Aggregated evidence for a single transaction from all agents."""
    transaction_id: str
    anomaly_score: float = 0.0
    anomaly_flags: list[str] = field(default_factory=list)
    phishing_risk: float = 0.0
    cross_correlation_score: float = 0.0
    geo_score: Optional[float] = None
    network_score: float = 0.0
    user_vulnerability: float = 0.0
    fraud_score: float = 0.0
    is_flagged: bool = False
    reasoning: str = ""


@dataclass
class UserBaseline:
    """Behavioral baseline for a single user, computed from their transaction history."""
    user_id: str
    total_transactions: int = 0
    avg_amount: float = 0.0
    std_amount: float = 0.0
    median_amount: float = 0.0
    p95_amount: float = 0.0

    # Per-type stats
    amount_stats_by_type: dict[str, dict[str, float]] = field(default_factory=dict)

    # Timing
    typical_hours: set[int] = field(default_factory=set)
    atypical_hours: set[int] = field(default_factory=set)
    transactions_per_day: float = 0.0
    transactions_per_week: float = 0.0

    # Known entities
    known_recipients: set[str] = field(default_factory=set)
    typical_payment_methods: set[str] = field(default_factory=set)

    # Financial patterns
    monthly_salary: float = 0.0
    monthly_rent: float = 0.0
    expected_monthly_expenses: float = 0.0
    balance_trend: float = 0.0  # avg monthly balance change
