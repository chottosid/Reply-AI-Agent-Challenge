"""LLM prompt templates for each agent."""

USER_PROFILING_PROMPT = """Extract a structured risk profile from this user's behavioral description.
The description may be in English, Italian, German, or French.

User description:
{description}

Return ONLY valid JSON with these fields:
{{
    "phishing_vulnerability": <float 0.0-1.0, how likely this user falls for phishing>,
    "tech_savviness": "<low|medium|high>",
    "travel_frequency": "<rare|occasional|frequent>",
    "max_travel_distance_km": <integer, maximum typical travel distance>,
    "spending_style": "<frugal|moderate|generous>",
    "digital_payment_comfort": "<low|medium|high>",
    "age_group_risk": "<vulnerable|normal|low-risk>",
    "key_risk_factors": [<list of specific risk factors extracted from the text>]
}}

Look for explicit mentions of phishing vulnerability (percentages like "50%", "51%"),
trust in messages, digital skills, age-related vulnerability, and spending patterns.
"""

PHISHING_CLASSIFICATION_PROMPT = """Classify this {msg_type} message as PHISHING or LEGITIMATE.

Message:
{message_text}

URLs found in message: {urls}

Consider these phishing indicators:
1. Does the sender domain match the claimed organization?
2. Are there typosquatting URLs (e.g., amaz0n instead of amazon, paypa1 instead of paypal)?
3. Does the message create artificial urgency or fear?
4. Does it request credentials, payment, or personal information?
5. Are there prize/lottery claims or too-good-to-be-be-true offers?

Return ONLY valid JSON:
{{
    "classification": "<PHISHING|LEGITIMATE>",
    "confidence": <float 0.0-1.0>,
    "technique_used": "<description of phishing technique or 'none'>",
    "targeted_brand": "<brand being impersonated or 'none'>"
}}
"""

VOICEMAIL_PHISHING_PROMPT = """Analyze this voicemail transcript for phishing indicators.
The voicemail was received by {user_name} at {timestamp}.

Transcript:
{transcript}

Determine if this voicemail is a phishing/social engineering attempt or a legitimate message.
Look for: urgency, requests for payment, credential harvesting, impersonation of authority.

Return ONLY valid JSON:
{{
    "classification": "<PHISHING|LEGITIMATE>",
    "confidence": <float 0.0-1.0>,
    "technique_used": "<description or 'none'>",
    "targeted_brand": "<impersonated entity or 'none'>"
}}
"""

BORDERLINE_TRANSACTION_PROMPT = """You are a fraud investigator. Analyze this transaction and determine if it is FRAUDULENT or LEGITIMATE.

User Profile:
- Name: {user_name}, Age: {age}, Job: {job}, Salary: {salary}
- City: {city}
- Phishing vulnerability: {vulnerability}

Transaction Details:
- ID: {transaction_id}
- Type: {transaction_type}
- Amount: {amount}
- Payment method: {payment_method}
- Timestamp: {timestamp}
- Recipient: {recipient_id}
- Location: {location}
- Description: {description}
- Balance after: {balance_after}

Evidence from other agents:
- Transaction anomaly score: {anomaly_score} (flags: {anomaly_flags})
- Phishing exposure: {phishing_exposure}
- Cross-correlation risk: {cross_correlation_score}
- Location consistency: {geo_result}
- Network anomaly: {network_score}

IMPORTANT: Asymmetric costs apply. Missing fraud (false negative) causes significant
financial damage and is much worse than incorrectly flagging a legitimate transaction (false positive).
When in doubt, lean toward flagging as fraudulent.

Return ONLY valid JSON:
{{
    "decision": "<fraud|legitimate>",
    "confidence": <float 0.0-1.0>,
    "reasoning": "<brief explanation>"
}}
"""
