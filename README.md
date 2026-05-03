# Reply AI Agents Challenge

A fraud detection system built for the Reply AI Agent Challenge. Think of it as a team of detective agents working together to spot suspicious transactions.

## The Team

We have 7 agents, each with a special job:

- **Librarian** — Organizes all the data (users, transactions, messages, locations)
- **Email Detective** — Spots phishing emails and scam texts
- **Pattern Spotter** — Learns your normal spending habits and flags the weird stuff
- **Connection Maker** — Links phishing attacks to suspicious transactions
- **Map Checker** — Uses GPS to verify you're where your card says you are
- **Network Mapper** — Draws a map of who sends money to whom (catches money laundering!)
- **The Judge** — Looks at all the evidence and makes the final call

## Quick Start

```bash
cd reply_mirror_pkg
source .venv/bin/activate

# Run on a dataset
python -m reply_mirror.main "../The+Truman+Show+-+validation" -o output/results.txt
```

## What It Does

The system reads in transaction data, GPS locations, emails, SMS messages, and voice transcripts. Each agent analyzes this data and assigns suspicious scores. The Judge combines everything and outputs a list of flagged transaction IDs — these are the ones that might be fraud.

## Why It Matters

Missing fraud costs way more than incorrectly flagging a legitimate transaction. That's why this system is tuned to catch more (higher recall) even if it means occasionally flagging something that turns out to be okay.

---

Built with 🐍 and 🤖 for the Reply AI Agent Challenge
