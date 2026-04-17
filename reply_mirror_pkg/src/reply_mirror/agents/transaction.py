"""Agent 3: Transaction Anomaly Detection — per-user baselines and anomaly scoring."""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
from langfuse import observe

from reply_mirror.agents.ingestion import IngestionAgent
from reply_mirror.models.data_models import (
    Transaction,
    TransactionEvidence,
    UserBaseline,
)

logger = logging.getLogger(__name__)


class TransactionAgent:
    """Builds per-user behavioral baselines and scores transactions for anomalies."""

    def __init__(self, ingestion: IngestionAgent) -> None:
        self.ingestion = ingestion
        self.baselines: dict[str, UserBaseline] = {}
        self.evidence: dict[str, TransactionEvidence] = {}

    @observe(name="transaction-agent-run")
    def run(self) -> dict[str, TransactionEvidence]:
        """Compute baselines and score all transactions."""
        self._build_baselines()
        self._score_transactions()
        logger.info(f"TransactionAgent: scored {len(self.evidence)} transactions")
        return self.evidence

    def _build_baselines(self) -> None:
        """Build behavioral baseline for each user from their transaction history."""
        # Group transactions by sender
        user_txns: dict[str, list[Transaction]] = defaultdict(list)
        for txn in self.ingestion.transactions:
            if txn.sender_id and not txn.sender_id.startswith("EMP"):
                user_txns[txn.sender_id].append(txn)

        for user_id, txns in user_txns.items():
            if not txns:
                continue

            baseline = UserBaseline(user_id=user_id)
            amounts = [t.amount for t in txns]
            baseline.total_transactions = len(txns)

            if amounts:
                baseline.avg_amount = float(np.mean(amounts))
                baseline.std_amount = (
                    float(np.std(amounts)) if len(amounts) > 1 else 0.0
                )
                baseline.median_amount = float(np.median(amounts))
                baseline.p95_amount = float(np.percentile(amounts, 95))

            # Per-type stats
            by_type: dict[str, list[float]] = defaultdict(list)
            for t in txns:
                by_type[t.transaction_type].append(t.amount)
            for ttype, type_amounts in by_type.items():
                baseline.amount_stats_by_type[ttype] = {
                    "mean": float(np.mean(type_amounts)),
                    "std": float(np.std(type_amounts))
                    if len(type_amounts) > 1
                    else 0.0,
                    "count": len(type_amounts),
                    "p95": float(np.percentile(type_amounts, 95))
                    if len(type_amounts) >= 2
                    else max(type_amounts),
                }

            # Timing patterns
            hours = [t.hour_of_day for t in txns]
            hour_counts = defaultdict(int)
            for h in hours:
                hour_counts[h] += 1
            if hour_counts:
                sorted_hours = sorted(
                    hour_counts.items(), key=lambda x: x[1], reverse=True
                )
                # Top 80% of activity hours are "typical"
                total = sum(hour_counts.values())
                cumulative = 0
                for h, count in sorted_hours:
                    cumulative += count
                    baseline.typical_hours.add(h)
                    if cumulative >= total * 0.8:
                        break
                baseline.atypical_hours = set(range(24)) - baseline.typical_hours

            # Transaction frequency
            if len(txns) > 1:
                date_range = (txns[-1].timestamp - txns[0].timestamp).days or 1
                baseline.transactions_per_day = len(txns) / date_range
                baseline.transactions_per_week = len(txns) / max(date_range / 7, 1)

            # Known recipients
            baseline.known_recipients = {t.recipient_id for t in txns if t.recipient_id}

            # Payment methods
            baseline.typical_payment_methods = {
                t.payment_method for t in txns if t.payment_method
            }

            # Financial patterns
            salary_txns = [t for t in txns if t.is_salary]
            if salary_txns:
                baseline.monthly_salary = float(
                    np.mean([t.amount for t in salary_txns])
                )

            rent_txns = [t for t in txns if t.is_rent]
            if rent_txns:
                baseline.monthly_rent = float(np.mean([t.amount for t in rent_txns]))

            # Balance trend
            if len(txns) > 2:
                balances = [t.balance_after for t in txns if t.balance_after]
                if len(balances) > 2:
                    x = np.arange(len(balances))
                    slope = np.polyfit(x, balances, 1)[0]
                    baseline.balance_trend = float(slope)

            self.baselines[user_id] = baseline

    def _score_transactions(self) -> None:
        """Score every transaction for anomaly signals."""
        for txn in self.ingestion.transactions:
            baseline = self.baselines.get(txn.sender_id)
            if not baseline:
                # No baseline — can't assess this user
                self.evidence[txn.transaction_id] = TransactionEvidence(
                    transaction_id=txn.transaction_id,
                    anomaly_score=0.0,
                )
                continue

            flags: list[str] = []
            scores: list[float] = []

            # 1. Amount z-score
            amount_score = self._score_amount(txn, baseline)
            if amount_score > 0:
                scores.append(amount_score)
                flags.append(f"amount_anomaly:{amount_score:.2f}")

            # 2. Timing anomaly
            timing_score = self._score_timing(txn, baseline)
            if timing_score > 0:
                scores.append(timing_score * 0.7)
                flags.append(f"timing_anomaly:hour={txn.hour_of_day}")

            # 3. Recipient novelty
            novelty_score = self._score_recipient_novelty(txn, baseline)
            if novelty_score > 0:
                scores.append(novelty_score * 0.8)
                flags.append(f"recipient_novelty:{txn.recipient_id}")

            # 4. Velocity anomaly
            velocity_score = self._score_velocity(txn, baseline)
            if velocity_score > 0:
                scores.append(velocity_score * 0.6)
                flags.append(f"velocity_anomaly:{velocity_score:.2f}")

            # 5. Type-method mismatch
            method_score = self._score_method_mismatch(txn, baseline)
            if method_score > 0:
                scores.append(method_score * 0.5)
                flags.append(f"method_mismatch:{txn.payment_method}")

            # 6. Balance deviation
            balance_score = self._score_balance_deviation(txn, baseline)
            if balance_score > 0:
                scores.append(balance_score * 0.6)
                flags.append(f"balance_deviation:{balance_score:.2f}")

            # 7. Round amount
            round_score = self._score_round_amount(txn, baseline)
            if round_score > 0:
                scores.append(round_score)
                flags.append(f"round_amount:{txn.amount:.2f}")

            # 8. Burst detection
            burst_score = self._score_burst(txn, baseline)
            if burst_score > 0:
                scores.append(burst_score)
                flags.append(f"burst:{burst_score:.2f}")

            # Legitimate transaction filter — only suppress when verified
            # IMPORTANT: This must come AFTER all signals to avoid leakage
            is_legitimate = False

            # Pattern 1: Salary from employer
            if txn.is_salary and txn.sender_id.startswith("EMP"):
                is_legitimate = True

            # Pattern 2: Rent to known property managers
            elif txn.is_rent and (
                txn.recipient_id.startswith("HOME")
                or txn.recipient_id.startswith("RENT")
                or txn.recipient_id.startswith("PROP")
            ):
                is_legitimate = True

            # Pattern 3: Known service providers (NEW)
            elif txn.recipient_id and (
                txn.recipient_id.startswith("SRV")
                or txn.recipient_id.startswith("PAY")
                or txn.recipient_id.startswith("DOM")
            ):
                is_legitimate = True

            # Pattern 4: Recurring payments (NEW)
            # Check if this (sender, recipient, ~amount) appears regularly
            if not is_legitimate and txn.recipient_id and txn.sender_id:
                user_txns = self.ingestion.transactions_by_sender.get(txn.sender_id, [])
                similar_txns = [
                    t
                    for t in user_txns
                    if t.recipient_id == txn.recipient_id
                    and abs(t.amount - txn.amount) < txn.amount * 0.1  # within 10%
                    and t.transaction_id != txn.transaction_id
                ]
                if (
                    len(similar_txns) >= 2
                ):  # appears at least 3 times total (including this one)
                    is_legitimate = True

            # Pattern 5: Insurance/subscription payments (NEW)
            if not is_legitimate and txn.description:
                desc_lower = txn.description.lower()
                if any(
                    keyword in desc_lower
                    for keyword in [
                        "insurance",
                        "assurance",
                        "versicherung",
                        "subscription",
                        "abonnement",
                    ]
                ):
                    is_legitimate = True

            if is_legitimate:
                scores = [0.0]
                flags = ["legitimate_pattern"]

            # Composite anomaly score — weighted blend of max and co-occurrence-boosted average
            if scores:
                n_above = sum(1 for s in scores if s >= 0.3)
                weighted_avg = sum(scores) / len(scores)
                co_occurrence_boost = 1.0 + 0.2 * math.log1p(n_above)
                max_signal = max(scores)
                anomaly = min(
                    0.6 * max_signal + 0.4 * weighted_avg * co_occurrence_boost, 1.0
                )
            else:
                anomaly = 0.0

            self.evidence[txn.transaction_id] = TransactionEvidence(
                transaction_id=txn.transaction_id,
                anomaly_score=min(anomaly, 1.0),
                anomaly_flags=flags,
            )

    def _score_amount(self, txn: Transaction, baseline: UserBaseline) -> float:
        """Score transaction amount against user's baseline for this type."""
        type_stats = baseline.amount_stats_by_type.get(txn.transaction_type)
        if not type_stats or type_stats["count"] < 2:
            # Compare against overall baseline
            if baseline.std_amount > 0:
                z = abs(txn.amount - baseline.avg_amount) / baseline.std_amount
                return min(z / 4.0, 1.0)
            return 0.0

        mean = type_stats["mean"]
        std = type_stats["std"]
        if std > 0:
            z = abs(txn.amount - mean) / std
            if z > 2.0:
                return min(z / 4.0, 1.0)
        elif txn.amount > type_stats["p95"] * 1.5:
            return 0.6
        return 0.0

    def _score_timing(self, txn: Transaction, baseline: UserBaseline) -> float:
        """Score transaction timing against user's typical hours."""
        if txn.hour_of_day in baseline.atypical_hours:
            if txn.is_nighttime:
                return 0.5  # nighttime is more suspicious
            return 0.2  # mild signal for non-night atypical hours
        return 0.0

    def _score_recipient_novelty(
        self, txn: Transaction, baseline: UserBaseline
    ) -> float:
        """Score based on whether the recipient is new to this user."""
        if not txn.recipient_id:
            return 0.0
        if txn.recipient_id not in baseline.known_recipients:
            # New recipient + large amount = more suspicious
            if baseline.avg_amount > 0 and txn.amount > baseline.avg_amount * 2:
                return 0.8
            return 0.4
        return 0.0

    def _score_velocity(self, txn: Transaction, baseline: UserBaseline) -> float:
        """Score based on unusual transaction frequency."""
        user_txns = self.ingestion.transactions_by_sender.get(txn.sender_id, [])
        if not user_txns:
            return 0.0

        # Count transactions in last 24h
        cutoff = txn.timestamp - timedelta(hours=24)
        recent = sum(1 for t in user_txns if cutoff <= t.timestamp <= txn.timestamp)

        if baseline.transactions_per_day > 0:
            expected_daily = baseline.transactions_per_day
            if recent > expected_daily * 5:  # 5x normal daily rate
                return min(
                    (recent - expected_daily * 5) / max(expected_daily * 3, 1), 1.0
                )
        elif recent > 8:
            return 0.7
        return 0.0

    def _score_method_mismatch(self, txn: Transaction, baseline: UserBaseline) -> float:
        """Score unusual payment method for this user."""
        if txn.payment_method and baseline.typical_payment_methods:
            if txn.payment_method not in baseline.typical_payment_methods:
                return 0.5
        return 0.0

    def _score_balance_deviation(
        self, txn: Transaction, baseline: UserBaseline
    ) -> float:
        """Score if balance after transaction is unexpectedly low."""
        if txn.balance_after <= 0:
            return 0.8
        if (
            baseline.monthly_salary > 0
            and txn.balance_after < baseline.monthly_salary * 0.1
        ):
            return 0.5
        return 0.0

    def _score_round_amount(self, txn: Transaction, baseline: UserBaseline) -> float:
        """Score transactions with suspiciously round amounts."""
        if txn.amount < 50 or txn.amount != int(txn.amount):
            return 0.0

        amount = int(txn.amount)
        score = 0.0

        # Score based on roundness level
        if amount % 1000 == 0:
            score = 0.5
        elif amount % 500 == 0:
            score = 0.4
        elif amount % 250 == 0:
            score = 0.35
        elif amount % 100 == 0:
            score = 0.3
        else:
            return 0.0

        # Only flag if amount is unusually large for this user
        if baseline.avg_amount > 0 and amount < baseline.avg_amount * 2:
            return 0.0

        return score

    def _score_burst(self, txn: Transaction, baseline: UserBaseline) -> float:
        """Score based on burst of transactions within a short window."""
        user_txns = self.ingestion.transactions_by_sender.get(txn.sender_id, [])
        if not user_txns:
            return 0.0

        # Count transactions from the same user within the last 1 hour
        cutoff = txn.timestamp - timedelta(hours=1)
        burst_count = sum(
            1 for t in user_txns if cutoff <= t.timestamp <= txn.timestamp
        )

        if baseline.transactions_per_day > 0:
            hourly_rate = baseline.transactions_per_day / 24
            if burst_count > max(hourly_rate * 10, 3):
                return min(burst_count / 10, 1.0)
        elif burst_count > 5:
            return 0.6
        return 0.0

    def get_evidence(self, transaction_id: str) -> Optional[TransactionEvidence]:
        return self.evidence.get(transaction_id)
