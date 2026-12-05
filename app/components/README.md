# components

## Overview
Provides reusable Streamlit UI card and header rendering components for the turbofan predictive maintenance dashboard.

## Interface
- `[cards.py:render_header]`: Renders the application HTML header.
- `[cards.py:render_metric_card]`: Renders an HTML KPI metric card.
- `[cards.py:render_health_semaphore]`: Renders an HTML health status semaphore card.

## Invariants
- None

## Side Effects
- `[cards.py:render_header]`, `[cards.py:render_metric_card]`, `[cards.py:render_health_semaphore]`: Render HTML content directly into the Streamlit UI via `st.markdown`.

## Verification
- Run: `pytest`
