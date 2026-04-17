"""Agent 7: Orchestrator — aggregates all evidence and produces the final fraud list."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
from langfuse import observe
from scipy.stats import median_abs_deviation
from openai import OpenAI

from reply_mirror.agents.ingestion import IngestionAgent
from reply_mirror.agents.transaction import TransactionAgent
from reply_mirror.config.prompts import BORDERLINE_TRANSACTION_PROMPT
from reply_mirror.config.settings import (
    CONVERGENCE_BOOST_MULTIPLIER,
    CONVERGENCE_BOOST_THRESHOLD,
    EXPECTED_FRAUD_RATE,
    FRAUD_THRESHOLD_HIGH,
    FRAUD_THRESHOLD_LOW,
    LLM_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    ORCHESTRATOR_WEIGHTS,
)
from reply_mirror.models.data_models import TransactionEvidence

logger = logging.getLogger(__name__)


class OrchestratorAgent:
    """Aggregates evidence from all agents, applies LLM reasoning for borderline
    cases, and produces the final list of fraudulent transaction IDs."""

    def __init__(
        self, ingestion: IngestionAgent, transaction: TransactionAgent
    ) -> None:
        self.ingestion = ingestion
        self.transaction = transaction
        self.fraud_scores: dict[str, float] = {}
        self.flagged_ids: list[str] = []

        self._llm_client: Optional[OpenAI] = None
        if OPENROUTER_API_KEY:
            self._llm_client = OpenAI(
                base_url=OPENROUTER_BASE_URL,
                api_key=OPENROUTER_API_KEY,
            )

    @observe(name="orchestrator-run")
    def run(self, output_path: str) -> list[str]:
        """Compute final fraud scores and write output file.

        Returns the list of flagged transaction IDs.
        """
        # Step 1: Composite scoring
        self._compute_composite_scores()

        # Step 2: Adaptive classification
        self._classify_transactions()

        # Step 3: LLM review for borderline cases
        self._review_borderline_cases()

        # Step 5: Write output
        self._write_output(output_path)

        logger.info(
            f"OrchestratorAgent: flagged {len(self.flagged_ids)} / "
            f"{len(self.ingestion.transactions)} transactions "
            f"({len(self.flagged_ids) / max(len(self.ingestion.transactions), 1) * 100:.1f}%)"
        )
        return self.flagged_ids

    def _compute_composite_scores(self) -> None:
        """Compute weighted composite fraud score for each transaction."""
        for txn_id, evidence in self.transaction.evidence.items():
            # Weighted combination of all signals
            cross_score = evidence.cross_correlation_score
            anomaly = evidence.anomaly_score
            geo = evidence.geo_score if evidence.geo_score is not None else 0.0
            network = evidence.network_score
            phishing = evidence.phishing_risk

            fraud_score = (
                ORCHESTRATOR_WEIGHTS["cross_correlation"] * cross_score
                + ORCHESTRATOR_WEIGHTS["anomaly"] * anomaly
                + ORCHESTRATOR_WEIGHTS["geo"] * geo
                + ORCHESTRATOR_WEIGHTS["network"] * network
                + ORCHESTRATOR_WEIGHTS["phishing_risk"] * phishing
            )

            # Boost: if both cross-correlation AND anomaly are high, that's very strong
            if cross_score > 0.5 and anomaly > 0.5:
                fraud_score = min(fraud_score * 1.3, 1.0)

            # Convergence boost: multiple independent signals agreeing = strong indicator
            signals_above = sum(
                1 for s in [cross_score, anomaly, geo, network, phishing] if s > 0.3
            )
            if signals_above >= CONVERGENCE_BOOST_THRESHOLD:
                fraud_score = min(fraud_score * CONVERGENCE_BOOST_MULTIPLIER, 1.0)

            evidence.fraud_score = fraud_score
            self.fraud_scores[txn_id] = fraud_score

    def _classify_transactions(self) -> None:
        """Classify transactions using adaptive threshold based on score distribution."""
        # Sort all transactions by fraud score descending
        scored = sorted(self.fraud_scores.items(), key=lambda x: x[1], reverse=True)

        total = len(scored)
        if total == 0:
            return

        # Calculate how many transactions to flag (target fraud rate)
        target_count = max(1, int(total * EXPECTED_FRAUD_RATE))

        # Also calculate a dynamic threshold based on the score distribution
        # Use median + MAD (robust to skew from near-zero scores)
        # CHANGED: Reduced from 2.0 * MAD to 1.0 * MAD for better recall (asymmetric costs)
        scores_list = [s for _, s in scored if s > 0]
        if scores_list:
            median_score = float(np.median(scores_list))
            mad = float(median_abs_deviation(scores_list))
            dynamic_threshold = median_score + 1.0 * mad if mad > 0 else 0.0
        else:
            dynamic_threshold = FRAUD_THRESHOLD_HIGH

        # Flag transactions via multiple passes:
        # Pass 1: Dynamic threshold
        # Pass 2: Rank-based (top N%)
        # Pass 3: Strong single-signal override (any signal > 0.7)
        flagged_by_threshold = set()
        flagged_by_rank = set()
        flagged_by_signal = set()

        for txn_id, score in scored:
            if score >= dynamic_threshold and score > 0:
                flagged_by_threshold.add(txn_id)

        for txn_id, score in scored[:target_count]:
            if score > 0:
                flagged_by_rank.add(txn_id)

        # Strong single-signal override: if ANY single component score > 0.7, flag it
        for txn_id, evidence in self.transaction.evidence.items():
            signals = [
                evidence.cross_correlation_score,
                evidence.anomaly_score,
                evidence.geo_score if evidence.geo_score is not None else 0.0,
                evidence.network_score,
                evidence.phishing_risk,
            ]
            if any(s > 0.7 for s in signals):
                flagged_by_signal.add(txn_id)

        # Combine all methods: flag if any pass qualifies
        all_flagged = flagged_by_threshold | flagged_by_rank | flagged_by_signal

        # Filter out clearly legitimate transactions (score = 0 or marked as legitimate)
        for txn_id in list(all_flagged):
            evidence = self.transaction.evidence[txn_id]
            if self.fraud_scores[txn_id] <= 0:
                all_flagged.discard(txn_id)
            if "legitimate_pattern" in evidence.anomaly_flags:
                all_flagged.discard(txn_id)

        for txn_id in all_flagged:
            self.transaction.evidence[txn_id].is_flagged = True

    def _review_borderline_cases(self) -> None:
        """Use LLM to review borderline cases.

        CHANGED: Widened window from (0.2, 0.7) to (FRAUD_THRESHOLD_LOW, 0.6)
        to capture more ambiguous cases given asymmetric costs.
        """
        if not self._llm_client:
            return

        borderline = [
            (txn_id, evidence)
            for txn_id, evidence in self.transaction.evidence.items()
            if not evidence.is_flagged
            and FRAUD_THRESHOLD_LOW < evidence.fraud_score < 0.6
        ]

        if not borderline:
            return

        # Scale LLM review cap with dataset size
        total_txns = len(self.ingestion.transactions)
        llm_cap = min(200, max(50, int(total_txns * 0.05)))

        logger.info(
            f"Reviewing {len(borderline)} borderline transactions with LLM (cap={llm_cap})"
        )

        # Batch process borderline cases
        for txn_id, evidence in borderline[:llm_cap]:
            txn = next(
                (t for t in self.ingestion.transactions if t.transaction_id == txn_id),
                None,
            )
            if not txn:
                continue

            user = self.ingestion.users.get(txn.sender_id)
            if not user:
                continue

            decision = self._llm_review_transaction(txn, evidence, user)
            if decision == "fraud":
                evidence.is_flagged = True
                evidence.reasoning = "LLM-flagged"

    def _llm_review_transaction(self, txn, evidence, user) -> str:
        """Send a single transaction to the LLM for fraud/legitimate decision."""
        # Build phishing exposure summary
        phishing_exposure = f"vulnerability={evidence.user_vulnerability:.2f}"
        if evidence.phishing_risk > 0:
            phishing_exposure += f", threat={evidence.phishing_risk:.2f}"
        if evidence.cross_correlation_score > 0:
            phishing_exposure += f", cross_corr={evidence.cross_correlation_score:.2f}"

        geo_result = (
            f"{evidence.geo_score:.2f}" if evidence.geo_score is not None else "N/A"
        )

        # Sanitize string fields to prevent JSON parsing errors
        def sanitize(s):
            if s is None:
                return "N/A"
            # Replace problematic characters
            return str(s).replace('"', "'").replace("\n", " ").replace("\r", "").strip()

        prompt = BORDERLINE_TRANSACTION_PROMPT.format(
            user_name=sanitize(user.full_name),
            age=user.age,
            job=sanitize(user.job),
            salary=user.salary,
            city=sanitize(user.residence.city),
            vulnerability=evidence.user_vulnerability,
            transaction_id=txn.transaction_id,
            transaction_type=txn.transaction_type,
            amount=txn.amount,
            payment_method=sanitize(txn.payment_method),
            timestamp=txn.timestamp.isoformat(),
            recipient_id=txn.recipient_id,
            location=sanitize(txn.location or "N/A"),
            description=sanitize(txn.description or "N/A"),
            balance_after=txn.balance_after,
            anomaly_score=f"{evidence.anomaly_score:.3f}",
            anomaly_flags=sanitize(", ".join(evidence.anomaly_flags[:5]) or "none"),
            phishing_exposure=sanitize(phishing_exposure),
            cross_correlation_score=f"{evidence.cross_correlation_score:.3f}",
            geo_result=sanitize(geo_result),
            network_score=f"{evidence.network_score:.3f}",
        )

        try:
            response = self._llm_client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=200,
            )
            content = response.choices[0].message.content.strip()
            content = re.sub(r"^```(?:json)?\s*", "", content)
            content = re.sub(r"\s*```$", "", content)
            result = json.loads(content)
            return result.get("decision", "legitimate")
        except Exception as e:
            logger.warning(
                f"LLM borderline review failed for {txn.transaction_id}: {e}"
            )
            return "legitimate"

    def _write_output(self, output_path: str) -> None:
        """Write flagged transaction IDs to output file."""
        self.flagged_ids = [
            txn_id
            for txn_id, evidence in self.transaction.evidence.items()
            if evidence.is_flagged
        ]

        # Validate
        total = len(self.ingestion.transactions)
        if len(self.flagged_ids) == 0:
            logger.warning("No transactions flagged! Flagging the most suspicious one.")
            # Flag the highest-scoring transaction
            if self.fraud_scores:
                best_id = max(self.fraud_scores, key=self.fraud_scores.get)
                self.flagged_ids = [best_id]

        if len(self.flagged_ids) == total:
            logger.warning("All transactions flagged! Removing the least suspicious.")
            # Remove the lowest-scoring transaction
            flagged_scores = [
                (tid, self.fraud_scores.get(tid, 0)) for tid in self.flagged_ids
            ]
            flagged_scores.sort(key=lambda x: x[1])
            self.flagged_ids.remove(flagged_scores[0][0])

        # Verify all IDs exist in input
        input_ids = {t.transaction_id for t in self.ingestion.transactions}
        self.flagged_ids = [tid for tid in self.flagged_ids if tid in input_ids]

        # Write output file
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for txn_id in sorted(self.flagged_ids):
                f.write(f"{txn_id}\n")

        logger.info(
            f"Output written to {output_path}: {len(self.flagged_ids)} transactions"
        )
