"""Cache simulator: replays recorded expert routing against a cache budget.

It reports the miss rate per layer, and it picks the score halving period and the slot quotas.
Design doc: Expert streaming (Cache policy) and Milestones (milestone 0).

Run it from the repository root:

    uv run tools/trace_sim/simulate.py
"""
