"""Agent 4: Geolocation Verification — GPS ↔ transaction cross-reference."""

from __future__ import annotations

import logging
from typing import Optional

from langfuse import observe

from reply_mirror.agents.ingestion import IngestionAgent
from reply_mirror.agents.transaction import TransactionAgent
from reply_mirror.config.settings import (
    GEO_DISTANCE_TRUSTED,
    GEO_DISTANCE_VERY_SUSPICIOUS,
)
from reply_mirror.models.data_models import TransactionEvidence
from reply_mirror.tools.geo_tools import (
    compute_distance_km,
    detect_impossible_travel,
    interpolate_position,
    score_location_consistency,
)

logger = logging.getLogger(__name__)


class GeolocationAgent:
    """Cross-references transaction locations with GPS data."""

    def __init__(
        self, ingestion: IngestionAgent, transaction: TransactionAgent
    ) -> None:
        self.ingestion = ingestion
        self.transaction = transaction

    @observe(name="geolocation-agent-run")
    def run(self) -> dict[str, TransactionEvidence]:
        """Compute geolocation consistency scores for all transactions."""
        scored = 0
        for txn in self.ingestion.transactions:
            evidence = self.transaction.get_evidence(txn.transaction_id)
            if not evidence:
                continue

            geo_score = self._score_transaction(txn)
            evidence.geo_score = geo_score
            if geo_score is not None and geo_score > 0.3:
                evidence.anomaly_flags.append(f"geo_anomaly:{geo_score:.2f}")
                scored += 1

        logger.info(
            f"GeolocationAgent: scored {scored} transactions with geo anomalies"
        )
        return self.transaction.evidence

    def _score_transaction(self, txn) -> Optional[float]:
        """Score a single transaction for geolocation consistency."""
        # Only score transactions from users with location data
        user_locs = self.ingestion.locations_by_user.get(txn.sender_id)
        if not user_locs:
            return None

        # Interpolate user position at transaction time
        user_pos = interpolate_position(user_locs, txn.timestamp)
        if user_pos is None:
            return None

        user_lat, user_lng = user_pos

        # Check for impossible travel (NEW)
        impossible_pairs = detect_impossible_travel(user_locs, max_speed_kmh=1000)
        if impossible_pairs:
            # Check if any impossible travel pairs bracket this transaction
            for ping1, ping2 in impossible_pairs:
                if ping1.timestamp <= txn.timestamp <= ping2.timestamp:
                    # Transaction occurs during impossible travel window
                    return 0.8

        # For in-person payments/withdrawals with explicit locations
        if txn.has_location and txn.transaction_type in (
            "in-person payment",
            "withdrawal",
        ):
            # Parse location string to approximate coordinates
            loc_coords = self._geocode_location(txn.location, txn.sender_id)
            if loc_coords:
                loc_lat, loc_lng = loc_coords
                distance = compute_distance_km(user_lat, user_lng, loc_lat, loc_lng)
                return score_location_consistency(distance)

        # For e-commerce/transfers: check if user is near their home city
        user = self.ingestion.users.get(txn.sender_id)
        if user and user.residence:
            home_lat = user.residence.lat
            home_lng = user.residence.lng
            distance_from_home = compute_distance_km(
                user_lat, user_lng, home_lat, home_lng
            )

            # If user is far from home, that's worth noting but not necessarily fraud
            if distance_from_home > 500:
                return min(distance_from_home / 2000, 0.5)

        return None

        # Interpolate user position at transaction time
        user_pos = interpolate_position(user_locs, txn.timestamp)
        if user_pos is None:
            return None

        user_lat, user_lng = user_pos

        # For in-person payments/withdrawals with explicit locations
        if txn.has_location and txn.transaction_type in (
            "in-person payment",
            "withdrawal",
        ):
            # Parse location string to approximate coordinates
            loc_coords = self._geocode_location(txn.location, txn.sender_id)
            if loc_coords:
                loc_lat, loc_lng = loc_coords
                distance = compute_distance_km(user_lat, user_lng, loc_lat, loc_lng)
                return score_location_consistency(distance)

        # For e-commerce/transfers: check if user is near their home city
        user = self.ingestion.users.get(txn.sender_id)
        if user and user.residence:
            home_lat = user.residence.lat
            home_lng = user.residence.lng
            distance_from_home = compute_distance_km(
                user_lat, user_lng, home_lat, home_lng
            )

            # If user is far from home, that's worth noting but not necessarily fraud
            if distance_from_home > 500:
                return min(distance_from_home / 2000, 0.5)

        return None

    def _geocode_location(
        self, location_str: str, user_id: str
    ) -> Optional[tuple[float, float]]:
        """Try to extract approximate coordinates from a location string.

        Location strings look like: "Ravenna - Ravenna Mosaic Cafe" or
        "Gautier - ATM Gautier City Center"

        Extracts the city name (token before ' - ') and matches against
        the user's own city only. Returns None if city is unknown.
        """
        user = self.ingestion.users.get(user_id)
        if not user:
            return None

        # Extract city name: take the part before " - " if present
        city_part = (
            location_str.split(" - ")[0].strip() if " - " in location_str else ""
        )

        # Check against user's home city first
        home_city = user.residence.city
        if home_city.lower() in location_str.lower():
            return (user.residence.lat, user.residence.lng)

        # If city_part was extracted, try matching it against known user cities
        if city_part:
            for uid, other_user in self.ingestion.users.items():
                if other_user.residence.city.lower() == city_part.lower():
                    return (other_user.residence.lat, other_user.residence.lng)

        # Unknown city — return None instead of guessing
        return None
