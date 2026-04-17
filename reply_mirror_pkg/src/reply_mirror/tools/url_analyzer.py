"""URL analysis tool for typosquatting detection and URL reputation scoring."""

from __future__ import annotations

import re
from urllib.parse import urlparse

# Brand names that are commonly impersonated
BRAND_NAMES = {
    "amazon", "paypal", "netflix", "dhl", "chase", "apple", "google",
    "microsoft", "facebook", "instagram", "whatsapp", "twitter", "ebay",
    "spotify", "adobe", "dropbox", "linkedin", "social security", "irs",
    "bank", "wells fargo", "citibank", "amex", "visa", "mastercard",
}

# Legitimate top-level domains for known services
LEGITIMATE_DOMAINS = {
    "amazon.com", "paypal.com", "netflix.com", "dhl.com", "chase.com",
    "apple.com", "google.com", "microsoft.com", "facebook.com", "instagram.com",
    "ebay.com", "spotify.com", "adobe.com", "dropbox.com", "linkedin.com",
    "ssa.gov", "irs.gov", "gov",
}

# Character substitutions used in typosquatting
TYPO_MAP = {"0": "o", "1": "l", "3": "e", "5": "s", "7": "t", "@": "a", "$": "s"}


def normalize_domain(domain: str) -> str:
    """Normalize a domain by undoing common typosquatting substitutions."""
    result = domain.lower()
    for char, replacement in TYPO_MAP.items():
        result = result.replace(char, replacement)
    return result


def extract_domain(url: str) -> str:
    """Extract the domain from a URL."""
    try:
        parsed = urlparse(url)
        return parsed.netloc or parsed.path.split("/")[0]
    except Exception:
        return ""


def is_typosquatting(domain: str) -> tuple[bool, str]:
    """Check if a domain is typosquatting a known brand.

    Returns (is_typosquatting, brand_being_impersonated).
    """
    normalized = normalize_domain(domain)

    for brand in BRAND_NAMES:
        brand_clean = brand.replace(" ", "")
        if brand_clean in normalized:
            # Check if it's NOT the legitimate domain
            is_legit = any(
                legit in domain.lower()
                for legit in LEGITIMATE_DOMAINS
                if brand_clean in legit
            )
            if not is_legit:
                return True, brand
    return False, ""


def is_suspicious_url(url: str) -> tuple[bool, str, float]:
    """Check if a URL is suspicious based on multiple heuristics.

    Returns (is_suspicious, reason, confidence).
    """
    domain = extract_domain(url)
    if not domain:
        return False, "", 0.0

    # Check typosquatting
    is_typo, brand = is_typosquatting(domain)
    if is_typo:
        return True, f"typosquatting:{brand}", 0.9

    # Check suspicious patterns in domain
    suspicious_patterns = [
        (r"-secure-\d", "secure-with-year pattern"),
        (r"-verify\d", "verify-with-number pattern"),
        (r"-pay\d", "pay-with-year pattern"),
        (r"secure-claim-", "secure-claim pattern"),
        (r"billing-update-", "billing-update pattern"),
        (r"secure\d+\.com", "secure-domain-with-number"),
        (r"verify-\w+-\d+", "verify-with-pattern"),
    ]
    for pattern, reason in suspicious_patterns:
        if re.search(pattern, domain, re.IGNORECASE):
            return True, reason, 0.85

    # Check for IP addresses as domains
    if re.match(r"\d+\.\d+\.\d+\.\d+", domain):
        return True, "ip-address-domain", 0.7

    return False, "", 0.0


def is_phishing_sender(sender: str, urls: list[str]) -> tuple[bool, str, float]:
    """Check if the sender is impersonating a brand but the URLs don't match.

    Returns (is_phishing, technique, confidence).
    """
    sender_lower = sender.lower()

    for brand in BRAND_NAMES:
        if brand in sender_lower:
            # Sender claims to be this brand
            for url in urls:
                domain = extract_domain(url)
                is_suspicious, reason, conf = is_suspicious_url(url)
                if is_suspicious:
                    return True, f"sender_impersonation:{brand}+{reason}", conf

                # Check if URL domain matches the brand
                brand_domain = brand.replace(" ", "") + ".com"
                if domain and brand_domain not in domain:
                    # Sender claims brand but URL is different domain
                    # Only flag if it's not a shortener
                    if "bit.ly" not in domain and "tinyurl" not in domain:
                        return True, f"domain_mismatch:{brand}_vs_{domain}", 0.7
    return False, "", 0.0


# Urgency/fear keywords common in phishing
URGENCY_KEYWORDS = [
    "urgent", "immediate", "suspend", "suspended", "locked", "lock",
    "verify within", "action required", "act now", "expire", "expired",
    "last warning", "final notice", "unauthorized", "unusual activity",
    "confirm your", "update your", "secure your", "verify your",
]

PRIZE_KEYWORDS = [
    "congratulations", "winner", "won", "prize", "claim your",
    "lottery", "inheritance", "beneficiary", "reward",
]

CREDENTIAL_KEYWORDS = [
    "update payment", "verify identity", "enter your password",
    "confirm your account", "login details", "credit card number",
    "social security number", "bank details",
]


def score_phishing_keywords(text: str) -> tuple[float, list[str]]:
    """Score text for phishing keywords. Returns (score, matched_keywords)."""
    text_lower = text.lower()
    matched = []
    score = 0.0

    for kw in URGENCY_KEYWORDS:
        if kw in text_lower:
            matched.append(kw)
            score += 0.15

    for kw in PRIZE_KEYWORDS:
        if kw in text_lower:
            matched.append(kw)
            score += 0.2

    for kw in CREDENTIAL_KEYWORDS:
        if kw in text_lower:
            matched.append(kw)
            score += 0.25

    return min(score, 1.0), matched
