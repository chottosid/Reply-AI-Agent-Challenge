"""Agent 5: Cross-Correlation — links phishing timelines to transaction anomalies."""

from __future__ import annotations

import logging

from langfuse import observe

from reply_mirror.agents.ingestion import IngestionAgent
from reply_mirror.agents.phishing import PhishingAgent
from reply_mirror.agents.transaction import TransactionAgent
from reply_mirror.config.settings import THREAT_WINDOW_DAYS
from reply_mirror.models.data_models import TransactionEvidence

logger = logging.getLogger(__name__)


class CrossCorrelationAgent:
    """Links phishing exposure to transaction anomalies in time windows.

    This is the key accuracy multiplier: a phishing-vulnerable user who was
    recently phished AND has an anomalous transaction = high confidence fraud.
    """

    def __init__(
        self,
        ingestion: IngestionAgent,
        phishing: PhishingAgent,
        transaction: TransactionAgent,
    ) -> None:
        self.ingestion = ingestion
        self.phishing = phishing
        self.transaction = transaction

    @observe(name="cross-correlation-run")
    def run(self) -> dict[str, TransactionEvidence]:
        """Compute cross-correlation scores for all transactions.

        Updates the evidence from the TransactionAgent with cross-correlation data.
        """
        for txn in self.ingestion.transactions:
            user_id = txn.sender_id
            if not user_id or user_id.startswith("EMP"):
                continue

            evidence = self.transaction.get_evidence(txn.transaction_id)
            if not evidence:
                continue

            # Get phishing exposure for this user before this transaction
            was_phished, phishing_severity, techniques = self.phishing.was_user_phished_before(
                user_id, txn.timestamp
            )

            if not was_phished:
                evidence.phishing_risk = 0.0
                evidence.cross_correlation_score = 0.0
                continue

            # Get user's phishing vulnerability
            vulnerability = self.ingestion.get_user_vulnerability(user_id)

            # Calculate threat level at transaction time (with decay)
            threat_level = self.phishing.get_threat_level(user_id, txn.timestamp)

            # The cross-correlation score uses an additive-dominant formula:
            # - Floors cross_score at 60% of phishing_risk even when anomaly is low
            # - Anomaly score can boost up to 100% of phishing_risk
            phishing_risk = threat_level * vulnerability
            cross_score = phishing_risk * (0.6 + 0.4 * evidence.anomaly_score)

            # Boost: if phishing technique is credential theft and transaction
            # is a large transfer to a new recipient, that's very suspicious
            if _is_credential_theft(techniques) and _is_suspicious_outflow(txn):
                cross_score = min(cross_score * 1.5, 1.0)

            evidence.phishing_risk = phishing_risk
            evidence.cross_correlation_score = cross_score
            evidence.user_vulnerability = vulnerability

            if cross_score > 0.3:
                evidence.anomaly_flags.append(
                    f"cross_correlation:phished={phishing_severity:.2f},vuln={vulnerability:.2f},threat={threat_level:.2f}"
                )

        logger.info(f"CrossCorrelationAgent: scored all transactions")
        return self.transaction.evidence


def _is_credential_theft(techniques: list[str]) -> bool:
    """Check if phishing technique involved credential theft."""
    credential_keywords = ["credential", "password", "login", "verify identity", "update payment"]
    combined = " ".join(techniques).lower()
    return any(kw in combined for kw in credential_keywords)


def _is_suspicious_outflow(txn) -> bool:
    """Check if transaction looks like a suspicious outflow."""
    if txn.transaction_type == "transfer" and txn.amount > 500:
        return True
    if txn.transaction_type == "e-commerce" and txn.amount > 200:
        return True
    return False
