"""Agent 6: Network Analysis — transaction graph for cross-user fraud patterns."""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timedelta

import networkx as nx
import numpy as np
from langfuse import observe

from reply_mirror.agents.ingestion import IngestionAgent
from reply_mirror.agents.transaction import TransactionAgent
from reply_mirror.models.data_models import TransactionEvidence

logger = logging.getLogger(__name__)


class NetworkAgent:
    """Builds transaction graph and detects network-level fraud patterns."""

    def __init__(self, ingestion: IngestionAgent, transaction: TransactionAgent) -> None:
        self.ingestion = ingestion
        self.transaction = transaction
        self.graph = nx.DiGraph()
        self.recipient_scores: dict[str, float] = {}  # recipient_id → anomaly score
        self.fan_out_scores: dict[str, float] = {}  # user_id → fan-out score
        self.chain_scores: dict[str, float] = {}  # transaction_id → chain score

    @observe(name="network-agent-run")
    def run(self) -> dict[str, TransactionEvidence]:
        """Build transaction graph and compute network anomaly scores."""
        self._build_graph()
        self._analyze_recipients()
        self._detect_fan_out()
        self._detect_chains()
        self._score_transactions()

        scored = sum(
            1 for e in self.transaction.evidence.values() if e.network_score > 0.3
        )
        logger.info(f"NetworkAgent: scored {scored} transactions with network anomalies")
        return self.transaction.evidence

    def _build_graph(self) -> None:
        """Build a directed, weighted transaction graph."""
        for txn in self.ingestion.transactions:
            if not txn.sender_id or not txn.recipient_id:
                continue

            sender = txn.sender_id
            recipient = txn.recipient_id

            # Add nodes
            self.graph.add_node(sender, type="user")
            self.graph.add_node(recipient, type="entity")

            # Add/update edge
            if self.graph.has_edge(sender, recipient):
                edge = self.graph[sender][recipient]
                edge["weight"] += txn.amount
                edge["count"] += 1
                edge["transactions"].append(txn.transaction_id)
            else:
                self.graph.add_edge(
                    sender, recipient,
                    weight=txn.amount,
                    count=1,
                    transactions=[txn.transaction_id],
                    first_seen=txn.timestamp,
                )

        logger.info(
            f"NetworkAgent: graph has {self.graph.number_of_nodes()} nodes, "
            f"{self.graph.number_of_edges()} edges"
        )

    def _analyze_recipients(self) -> None:
        """Score recipients for suspicious patterns."""
        # Compute dataset-relative sender threshold
        n_unique_senders = len({
            txn.sender_id for txn in self.ingestion.transactions
            if txn.sender_id and not txn.sender_id.startswith("EMP")
        })
        sender_threshold = max(3, int(0.3 * n_unique_senders))
        logger.info(f"NetworkAgent: sender threshold = {sender_threshold} (from {n_unique_senders} unique senders)")

        recipient_stats: dict[str, dict] = defaultdict(lambda: {
            "unique_senders": set(),
            "total_amount": 0.0,
            "count": 0,
            "first_seen": None,
            "amounts": [],
        })

        for txn in self.ingestion.transactions:
            if not txn.recipient_id:
                continue
            stats = recipient_stats[txn.recipient_id]
            stats["unique_senders"].add(txn.sender_id)
            stats["total_amount"] += txn.amount
            stats["count"] += 1
            stats["amounts"].append(txn.amount)
            if stats["first_seen"] is None or txn.timestamp < stats["first_seen"]:
                stats["first_seen"] = txn.timestamp

        # Auto-detect legitimate recipients: receiving from >50% of users with low amount variance
        legit_recipients = set()
        for recipient_id, stats in recipient_stats.items():
            n_senders = len(stats["unique_senders"])
            if n_senders > max(2, n_unique_senders * 0.5):
                # High sender ratio — likely a utility/subscription/employer
                amounts = stats["amounts"]
                if len(amounts) > 2:
                    mean_amt = float(np.mean(amounts))
                    std_amt = float(np.std(amounts))
                    if mean_amt > 0 and std_amt / mean_amt < 1.0:  # low variance relative to mean
                        legit_recipients.add(recipient_id)
            # Also keep hardcoded known prefixes
            prefix = recipient_id[:4] if recipient_id else ""
            if prefix in {"HOME", "RENT", "PAY", "EMP", "DOM"}:
                legit_recipients.add(recipient_id)

        # Score recipients based on anomaly indicators
        for recipient_id, stats in recipient_stats.items():
            if recipient_id in legit_recipients:
                self.recipient_scores[recipient_id] = 0.0
                continue

            score = 0.0
            n_senders = len(stats["unique_senders"])

            # Heavily shared recipients (many unique senders) are suspicious
            if n_senders > sender_threshold:
                score += 0.4

            # Recipients with very high total amounts
            avg_amount = stats["total_amount"] / max(stats["count"], 1)
            if avg_amount > 1000:
                score += 0.3

            # Recipients that appeared suddenly with high volume
            if stats["count"] > 3:
                # Check if all transactions came in a short window
                if stats["amounts"]:
                    amounts = stats["amounts"]
                    if len(amounts) > 2:
                        amount_std = float(np.std(amounts))
                        if amount_std > float(np.mean(amounts)):
                            score += 0.3

            self.recipient_scores[recipient_id] = min(score, 1.0)

    def _detect_fan_out(self) -> None:
        """Detect fan-out pattern: a sender rapidly contacting many new recipients."""
        # Use dynamically detected legitimate recipients
        for sender_id, transactions in self.ingestion.transactions_by_sender.items():
            # Skip EMP senders
            if sender_id.startswith("EMP"):
                continue

            sorted_txns = sorted(transactions, key=lambda t: t.timestamp)
            seen_recipients: set[str] = set()
            max_new_in_window = 0

            for i, txn in enumerate(sorted_txns):
                recipient = txn.recipient_id
                is_legit = recipient in self.recipient_scores and self.recipient_scores[recipient] == 0.0
                prefix = recipient[:4] if recipient else ""
                is_known = prefix in {"HOME", "RENT", "PAY", "EMP", "DOM"} or is_legit
                if is_known:
                    seen_recipients.add(recipient)
                    continue

                window_start = txn.timestamp
                new_count = 0
                # Count new recipients within a 24h sliding window starting here
                for j in range(i, len(sorted_txns)):
                    if sorted_txns[j].timestamp - window_start > timedelta(hours=24):
                        break
                    r = sorted_txns[j].recipient_id
                    r_legit = r in self.recipient_scores and self.recipient_scores[r] == 0.0
                    r_prefix = r[:4] if r else ""
                    if r_prefix in {"HOME", "RENT", "PAY", "EMP", "DOM"} or r_legit:
                        continue
                    if r not in seen_recipients:
                        new_count += 1

                if new_count > max_new_in_window:
                    max_new_in_window = new_count

                seen_recipients.add(recipient)

            if max_new_in_window > 3:
                self.fan_out_scores[sender_id] = min(max_new_in_window / 5.0, 1.0)

        logger.info(
            f"NetworkAgent: fan-out detected for {len(self.fan_out_scores)} senders"
        )

    def _detect_chains(self) -> None:
        """Detect layering chains: A→B→C where B forwards within 24h and has low degree."""
        for a, b, ab_data in self.graph.edges(data=True):
            ab_txn_ids = ab_data.get("transactions", [])
            if not ab_txn_ids:
                continue

            # Look up the A→B transaction timestamps
            ab_timestamps: dict[str, datetime] = {}
            for txn in self.ingestion.transactions:
                if txn.transaction_id in ab_txn_ids:
                    ab_timestamps[txn.transaction_id] = txn.timestamp

            # Check B's outgoing edges B→C
            for _, c, bc_data in self.graph.out_edges(b, data=True):
                bc_txn_ids = bc_data.get("transactions", [])
                if not bc_txn_ids:
                    continue

                # Check B's total degree — low-degree intermediaries are suspicious
                b_degree = self.graph.in_degree(b) + self.graph.out_degree(b)
                if b_degree > 3:
                    continue

                # Look up B→C transaction timestamps
                for txn in self.ingestion.transactions:
                    if txn.transaction_id not in bc_txn_ids:
                        continue
                    bc_ts = txn.timestamp

                    # Find A→B transaction within 24h before B→C
                    for ab_txn_id, ab_ts in ab_timestamps.items():
                        delta = bc_ts - ab_ts
                        if timedelta(0) <= delta <= timedelta(hours=24):
                            # Score both transactions in the chain
                            self.chain_scores[ab_txn_id] = min(
                                self.chain_scores.get(ab_txn_id, 0.0) + 0.5, 1.0
                            )
                            self.chain_scores[txn.transaction_id] = min(
                                self.chain_scores.get(txn.transaction_id, 0.0) + 0.5, 1.0
                            )

        logger.info(
            f"NetworkAgent: chain patterns detected in {len(self.chain_scores)} transactions"
        )

    def _score_transactions(self) -> None:
        """Assign network anomaly scores to transactions."""
        for txn in self.ingestion.transactions:
            evidence = self.transaction.get_evidence(txn.transaction_id)
            if not evidence:
                continue

            network_score = 0.0

            # Check recipient anomaly
            recipient_score = self.recipient_scores.get(txn.recipient_id, 0.0)
            network_score = max(network_score, recipient_score * 0.7)

            # Fraud contagion: if recipient has high score, propagate partial score to sender
            if recipient_score > 0.3:
                contagion = recipient_score * 0.3
                network_score = max(network_score, contagion)

            # Check if this is a first interaction with this recipient
            if txn.sender_id in self.graph and txn.recipient_id in self.graph:
                if self.graph.has_edge(txn.sender_id, txn.recipient_id):
                    edge = self.graph[txn.sender_id][txn.recipient_id]
                    if edge["count"] == 1:
                        # Only one interaction with this recipient
                        if recipient_score > 0.3:
                            network_score = max(network_score, 0.5)

            # Fan-out detection score
            fan_score = self.fan_out_scores.get(txn.sender_id, 0.0)
            network_score = max(network_score, fan_score)

            # Chain detection score
            chain_score = self.chain_scores.get(txn.transaction_id, 0.0)
            network_score = max(network_score, chain_score)

            evidence.network_score = min(network_score, 1.0)
            if network_score > 0.3:
                evidence.anomaly_flags.append(f"network_anomaly:{network_score:.2f}")
