"""Configuration and settings."""

import os

from dotenv import load_dotenv

load_dotenv()

# OpenRouter
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "anthropic/claude-sonnet-4.6"

# Langfuse
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

# Agent parameters
THREAT_WINDOW_DAYS = 14  # How long a user stays at elevated risk after phishing
FRAUD_THRESHOLD_HIGH = 0.5  # Auto-flag (lowered from 0.7 for better recall)
FRAUD_THRESHOLD_LOW = 0.15  # Auto-clear (lowered from 0.3 for wider borderline review)
EXPECTED_FRAUD_RATE = 0.25  # Observed 20-23% fraud rate, set to 25% to favor recall

# Orchestrator weights for composite fraud score
# Rebalanced: anomaly is primary, cross-corr reduced, network increased
ORCHESTRATOR_WEIGHTS = {
    "anomaly": 0.35,  # was 0.30 — primary signal
    "cross_correlation": 0.25,  # was 0.35 — still important but not dominant
    "geo": 0.15,  # unchanged
    "network": 0.15,  # was 0.10 — underweighted previously
    "phishing_risk": 0.10,  # unchanged
}

# Multi-signal convergence boost
CONVERGENCE_BOOST_THRESHOLD = (
    2  # lowered from 3 — 2 independent signals is strong evidence
)
CONVERGENCE_BOOST_MULTIPLIER = 1.4

# Geolocation thresholds (km)
GEO_DISTANCE_TRUSTED = 5.0
GEO_DISTANCE_SUSPICIOUS = 50.0
GEO_DISTANCE_VERY_SUSPICIOUS = 200.0
GEO_IMPOSSIBLE_TRAVEL_KMH = 1000.0
