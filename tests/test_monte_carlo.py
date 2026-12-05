"""Unit Tests for Monte Carlo Degradation Engine and Fleet Simulation."""

import pytest
import numpy as np

from src.monte_carlo_engine import MonteCarloDegradationEngine, generate_fleet_status


class TestMonteCarloEngine:
    """Verifies that the Monte Carlo engine executes >= 1,000 runs, adheres to physical bounds,
    and returns monotonically ordered percentiles (P10 <= P50 <= P90).
    """

    def test_minimum_1000_runs_enforced(self):
        engine = MonteCarloDegradationEngine(n_simulations=500)
        assert engine.n_simulations >= 1000

    def test_simulation_percentiles_order(self):
        engine = MonteCarloDegradationEngine(n_simulations=1000, random_seed=42)
        res = engine.simulate_engine_lifetime(
            current_cycle=100, estimated_rul=40.0, operational_severity=1.0
        )

        assert res["n_simulations"] == 1000
        assert len(res["failure_cycles"]) == 1000

        p10 = res["percentiles"]["P10_conservador"]
        p50 = res["percentiles"]["P50_mediano"]
        p90 = res["percentiles"]["P90_optimista"]

        assert p10 <= p50 <= p90
        assert p10 >= 100  # Cannot fail before current cycle

    def test_simulation_median_coherence_unit_severity(self):
        engine = MonteCarloDegradationEngine(n_simulations=1000, random_seed=42)
        res = engine.simulate_engine_lifetime(
            current_cycle=100, estimated_rul=40.0, operational_severity=1.0
        )
        p50 = res["percentiles"]["P50_mediano"]
        assert 132 <= p50 <= 148

    def test_fleet_initialization(self):
        fleet = generate_fleet_status(n_engines=20)
        assert len(fleet) == 20
        assert all("id" in m for m in fleet)
        assert all("health_pct" in m for m in fleet)
        assert all(m["status_code"] in [0, 1, 2] for m in fleet)
