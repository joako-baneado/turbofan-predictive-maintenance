# views

## Overview
Provides the three interactive Streamlit dashboard views for the turbofan predictive maintenance application: scenario calibration (`vista1_escenario.py`), 20-turbine fleet projection with Monte Carlo uncertainty (`vista2_flota.py`), and Top 10 critical turbine prioritization (`vista3_priorizacion.py`).

## Interface
- `[vista1_escenario.py:render_vista_escenario]`: Renders interactive scenario calibration view for real-time operational parameter adjustments and health gauge recalculations.
- `[vista2_flota.py:ROOT_DIR]`: Absolute `Path` constant resolving the project root directory.
- `[vista2_flota.py:init_fleet_state]`: Initializes fleet data and simulation step counters in Streamlit session state if not already initialized.
- `[vista2_flota.py:render_vista_flota]`: Renders 20-turbine fleet projection dashboard with cycle stepping, forced maintenance stop trigger, and 1,000-run Monte Carlo uncertainty analysis.
- `[vista3_priorizacion.py:ROOT_DIR]`: Absolute `Path` constant resolving the project root directory.
- `[vista3_priorizacion.py:render_vista_priorizacion]`: Renders Top 10 critical turbine horizontal ranking and historical C-MAPSS durability distribution comparison.

## Invariants
- `[vista1_escenario.py:rul_estimado]`: Estimated RUL is lower-bounded at `0` via `max(round(expected_nominal_life - ciclo_actual), 0)`.
- `[vista1_escenario.py:health_pct]`: Health percentage is clamped between `0.0` and `100.0` via `max(min(round((rul_estimado / 125.0) * 100.0, 1), 100.0), 0.0)`.
- `[vista1_escenario.py:prob_falla_30]`: 30-cycle failure probability is capped at `0.99` for critical RUL (`<=10`) and floored at `0.01` for normal RUL (`>30`).
- `[vista2_flota.py:render_vista_flota]`: Stepped engine RUL is lower-bounded at `0` via `max(m['estimated_rul'] - 5, 0)` and health percentage is clamped between `0.0` and `100.0`.
- `[vista2_flota.py:render_vista_flota]`: Forced maintenance overhaul resets `health_pct` to `100.0`, `estimated_rul` to `125`, `status_code` to `0`, and `is_grounded` to `True`.
- `[vista2_flota.py:render_vista_flota]`: Monte Carlo degradation engine is instantiated with `n_simulations=1000` and `random_seed=42`.
- `[vista3_priorizacion.py:render_vista_priorizacion]`: Top critical engines list is partitioned to the 10 engines with lowest estimated RUL via `sorted(fleet, key=lambda x: x['estimated_rul'])[:10]`.
- `[vista3_priorizacion.py:render_vista_priorizacion]`: 30-day failure risk percentage is clamped between `1.0%` (`0.01`) and `99.0%` (`0.99`) from the Dual-Head classification output.
- `[vista3_priorizacion.py:render_vista_priorizacion]`: Historical Weibull distribution generation enforces deterministic reproducibility via `np.random.seed(42)`.

## Side Effects
- `[vista1_escenario.py:render_vista_escenario]`: Mutates Streamlit UI state by emitting interactive sliders, metric cards, health semaphores, and Plotly gauge charts.
- `[vista2_flota.py:ROOT_DIR]`, `[vista3_priorizacion.py:ROOT_DIR]`: Mutate `sys.path` by inserting the project root directory at index `0` if not already present.
- `[vista2_flota.py:init_fleet_state]`, `[vista2_flota.py:render_vista_flota]`, `[vista3_priorizacion.py:render_vista_priorizacion]`: Mutate `st.session_state` (`fleet_data`, `simulation_step`), trigger `st.rerun()`, and render Plotly charts/dataframes.
- `[vista3_priorizacion.py:render_vista_priorizacion]`: Mutates global NumPy random state via `np.random.seed(42)`.

## Verification
- Run: `pytest`
