# services

## Overview
Shared offline PyTorch inference, scenario perturbation, and cross-view fleet state initialization layer for the Streamlit dashboard.

## Interface
- `[inference_service.py:MODEL_REGISTRY]`: Maps `"LSTM"`, `"GRU"`, `"MLP"`, `"Conv1D"`, `"MiniTransformer"` to `(ModelClass, checkpoint_filename, spanish_label)`.
- `[inference_service.py:SEVERITY_FACTORS]`, `[DEFAULT_SCENARIO_PARAMS]`: Operational stress multipliers and baseline scenario defaults.
- `[inference_service.py:compute_scenario_wear_factor]`: Computes bounded `[0.5, 2.5]` operational wear multiplier from scenario sliders.
- `[inference_service.py:load_artifacts]`: `@st.cache_resource` loader for `preprocessing_fd001.joblib` and available `.pt` checkpoints.
- `[inference_service.py:load_fd001_data]`: `@st.cache_data` loader for `FD001` test windows, real `train_FD001.txt` lifespans, train sensor stds, and 20 stratified fleet IDs (`3` Crítico, `5` Alerta, `12` Normal).
- `[inference_service.py:init_fleet_state]`: Initializes `st.session_state["fleet_engines"]`.
- `[inference_service.py:apply_scenario_perturbation]`: Applies signed physical perturbations to `USEFUL_SENSORS` and delegates feature extraction and scaling to `src.data_pipeline`.
- `[inference_service.py:predict_batch]`: Runs batched `torch.no_grad()` inference returning `rul_pred`, `health_pct`, 3-class `probs`, `prob_falla_30`, and `status_code`.

## Invariants
- `[inference_service.py:apply_scenario_perturbation]`: Strictly calls `transform_features` (never `.fit()`) and clamps output tensors to `[0.0, 1.0]` with shape `(30, 46)`.
- `[inference_service.py:predict_batch]`: Clamps `rul_pred` to `[0, 125]`, `prob_falla_30` to `[0.01, 0.99]`, and aligns `status_code` deterministically to `rul_pred` thresholds (`>30`, `11-30`, `<=10`).

## Side Effects
- `[inference_service.py:load_artifacts]`, `[load_fd001_data]`: Read `.pt`, `.joblib`, and raw C-MAPSS `.txt` files from local disk into Streamlit caches.
- `[inference_service.py:init_fleet_state]`: Mutates `st.session_state["fleet_engines"]`.

## Verification
- Run: `pytest`
