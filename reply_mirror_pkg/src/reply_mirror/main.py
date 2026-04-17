"""Reply Mirror — Main entry point for the fraud detection pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import uuid

from langfuse import Langfuse, propagate_attributes

from reply_mirror.agents.cross_correlation import CrossCorrelationAgent
from reply_mirror.agents.geolocation import GeolocationAgent
from reply_mirror.agents.ingestion import IngestionAgent
from reply_mirror.agents.network import NetworkAgent
from reply_mirror.agents.orchestrator import OrchestratorAgent
from reply_mirror.agents.phishing import PhishingAgent
from reply_mirror.agents.transaction import TransactionAgent
from reply_mirror.config.settings import LANGFUSE_HOST, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger("reply_mirror")


def find_data_dir(scenario_path: str) -> str:
    """Find the actual data directory inside a scenario folder.

    Handles nested structure like 'Brave+New+World+-+train/Brave New World - train/'
    """
    scenario = Path(scenario_path)
    if not scenario.exists():
        raise FileNotFoundError(f"Scenario directory not found: {scenario_path}")

    # Check if data files are directly in this directory
    if (scenario / "transactions.csv").exists():
        return str(scenario)

    # Look for nested directory
    for child in scenario.iterdir():
        if child.is_dir() and not child.name.startswith(".") and not child.name.startswith("__"):
            if (child / "transactions.csv").exists():
                return str(child)

    raise FileNotFoundError(
        f"No data directory with transactions.csv found in: {scenario_path}"
    )


def run_pipeline(scenario_path: str, output_path: str, use_llm: bool = True) -> tuple[list[str], str]:
    """Run the full fraud detection pipeline on a scenario.

    Args:
        scenario_path: Path to the scenario directory.
        output_path: Path for the output file.
        use_llm: Whether to use LLM for user profiling and phishing detection.

    Returns:
        Tuple of (flagged transaction IDs, langfuse session ID).
    """
    data_dir = find_data_dir(scenario_path)
    logger.info(f"Processing scenario: {data_dir}")

    # Generate a unique session ID for this pipeline run
    session_id = str(uuid.uuid4())
    logger.info(f"Langfuse session ID: {session_id}")

    # Initialize Langfuse
    langfuse = None
    if LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY:
        langfuse = Langfuse(
            public_key=LANGFUSE_PUBLIC_KEY,
            secret_key=LANGFUSE_SECRET_KEY,
            host=LANGFUSE_HOST,
        )
        logger.info("Langfuse observability enabled")

    # Wrap entire pipeline in propagate_attributes so all traces share session_id
    with propagate_attributes(session_id=session_id):
        # Agent 1: Ingestion
        logger.info("=== Phase 1: Ingestion & Profiling ===")
        ingestion = IngestionAgent()
        ingestion.run(data_dir)

        if use_llm:
            logger.info("Profiling users with LLM...")
            ingestion.profile_users()
        else:
            logger.info("Profiling users with regex fallback...")
            ingestion._regex_profile_users()

        # Agent 3: Transaction Anomaly Detection
        logger.info("=== Phase 2: Transaction Anomaly Detection ===")
        transaction = TransactionAgent(ingestion)
        transaction.run()

        # Agent 2: Phishing Detection
        logger.info("=== Phase 3: Phishing Detection ===")
        phishing = PhishingAgent(ingestion)
        phishing.run()

        # Agent 5: Cross-Correlation
        logger.info("=== Phase 4: Cross-Correlation ===")
        cross_corr = CrossCorrelationAgent(ingestion, phishing, transaction)
        cross_corr.run()

        # Agent 4: Geolocation
        logger.info("=== Phase 5: Geolocation Verification ===")
        geo = GeolocationAgent(ingestion, transaction)
        geo.run()

        # Agent 6: Network Analysis
        logger.info("=== Phase 6: Network Analysis ===")
        network = NetworkAgent(ingestion, transaction)
        network.run()

        # Agent 7: Orchestrator
        logger.info("=== Phase 7: Orchestration & Output ===")
        orchestrator = OrchestratorAgent(ingestion, transaction)
        flagged = orchestrator.run(output_path)

    # Flush Langfuse traces
    if langfuse:
        langfuse.flush()

    logger.info(f"=== Done: {len(flagged)} fraudulent transactions identified ===")
    logger.info(f"=== Langfuse Session ID: {session_id} ===")
    return flagged, session_id


def main() -> None:
    parser = argparse.ArgumentParser(description="Reply Mirror Fraud Detection System")
    parser.add_argument(
        "scenario",
        help="Path to the scenario data directory",
    )
    parser.add_argument(
        "-o", "--output",
        default="output/fraudulent_ids.txt",
        help="Output file path (default: output/fraudulent_ids.txt)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Disable LLM calls (use regex/rules only)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger("reply_mirror").setLevel(logging.DEBUG)

    flagged, session_id = run_pipeline(args.scenario, args.output, use_llm=not args.no_llm)
    print(f"\nFlagged {len(flagged)} fraudulent transactions.")
    print(f"Output written to: {args.output}")
    print(f"Langfuse Session ID: {session_id}")


if __name__ == "__main__":
    main()
