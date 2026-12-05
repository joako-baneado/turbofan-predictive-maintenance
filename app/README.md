# app

## Overview
Streamlit web application package orchestrating the multi-view turbofan predictive maintenance dashboard, layout styling, and view routing.

## Interface
- `[app.py:ROOT_DIR]`: Absolute `Path` constant resolving the project root directory.
- `[app.py:APP_DIR]`: Absolute `Path` constant resolving the application root directory.
- `[app.py:main]`: Main interactive entry point orchestrating the multi-view Streamlit dashboard, layout styling, sidebar controls, and view routing.
- Subdirectories:
  - [components](./components/README.md): Reusable Streamlit UI card and header components.
  - [services](./services/README.md): Shared offline PyTorch inference and scenario perturbation service.
  - [views](./views/README.md): Three interactive dashboard views (scenario calibration, fleet projection, critical prioritization).

## Invariants
- `[app.py:ROOT_DIR]`, `[app.py:APP_DIR]`: Inserted into `sys.path` at index `0` only if not already present.
- `[app.py:sys.modules]`: Deletes `'app'` from `sys.modules` if present and lacking `'__path__'` attribute to prevent shadowing the `app` package.
- `[app.py:main]`: Module selection defaults to `'Vista 1: Calibración de Escenario'` (`index=0`) and dispatches exclusively to `render_vista_escenario`, `render_vista_flota`, or `render_vista_priorizacion`.

## Side Effects
- `[app.py:ROOT_DIR]`, `[app.py:APP_DIR]`: Mutate `sys.path` by prepending `ROOT_DIR` and `APP_DIR` at index `0`.
- `[app.py:sys.modules]`: Mutates `sys.modules` by removing `'app'` entry if not a package.
- `[app.py:main]`: Mutates Streamlit UI state via `st.set_page_config`, custom CSS injection, sidebar widget rendering, and view rendering calls.

## Verification
- Run: `pytest`
