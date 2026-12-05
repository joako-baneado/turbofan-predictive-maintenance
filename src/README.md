# src

## Overview
Core machine learning, data pipeline, evaluation, and Monte Carlo simulation library for C-MAPSS turbofan Remaining Useful Life (RUL) prediction and risk classification.

## Interface
- `[config.py]`: Project path constants (`PROJECT_ROOT`, `DATA_DIR`, `RAW_DATA_DIR`, `PROCESSED_DATA_DIR`, `MODELS_DIR`, `REPORTS_DIR`), C-MAPSS schema (`INDEX_COLS`, `SETTING_COLS`, `SENSOR_COLS`, `RAW_COLS`, `USEFUL_SENSORS`, `SENSOR_CATEGORIES`), and training/threshold constants (`LOOKBACK_WINDOW`, `RUL_CLIPPING_MAX`, `ALERT_THRESHOLD`, `CRITICAL_THRESHOLD`, `CLASS_NAMES`, `RANDOM_SEED`, `DEFAULT_TRAIN_PARAMS`).
- `[data_pipeline.py]`: `load_raw_subset`, `compute_target_labels`, `train_operational_clustering`, `build_three_feature_families`, `fit_zero_leakage_scaler`, `transform_features`.
- `[dataset_generator.py]`: `TurbofanSequenceDataset`, `generate_train_val_sequences`, `generate_test_sequences`, `prepare_data_loaders`.
- `[models_mlp.py]`: `DeepMLP` (4-hidden-layer MLP with L2 regularization, Dropout, and Dual-Head outputs).
- `[models_recurrent.py]`: `SimpleRNNModel`, `LSTMModel`, `GRUModel` (2-layer recurrent architectures with Dual-Head outputs).
- `[models_optional.py]`: `Conv1DModel`, `PositionalEncoding`, `MiniTransformerModel`.
- `[vanishing_gradient.py]`: `extract_gradient_norms_bptt`, `benchmark_vanishing_gradient`, `plot_vanishing_gradient`.
- `[metrics_evaluation.py]`: `compute_nasa_phm_score`, `evaluate_model_performance`, `build_comparison_dataframe`.
- `[monte_carlo_engine.py]`: `MonteCarloDegradationEngine`, `generate_fleet_status`.
- `[train_export.py]`: `compute_sensor_degradation_signs`, `build_model_specs`, `train_single_model`, `main` (offline training & export of `.pt` checkpoints and `preprocessing_fd001.joblib`).

## Invariants
- `[config.py]`: `LOOKBACK_WINDOW` is fixed at `30` cycles, `RUL_CLIPPING_MAX` at `125` cycles, `ALERT_THRESHOLD` at `30`, and `CRITICAL_THRESHOLD` at `10`.
- `[data_pipeline.py:load_raw_subset]`: Raises `FileNotFoundError` if train, test, or RUL ground truth files are missing.
- `[data_pipeline.py:compute_target_labels]`: Clips RUL at `clip_max` (`125`) and assigns risk classes `{0: RUL > 30, 1: 10 < RUL <= 30, 2: RUL <= 10}`.
- `[data_pipeline.py:fit_zero_leakage_scaler]`: Scaler feature range is constrained to `(0.0, 1.0)`.
- `[dataset_generator.py:prepare_data_loaders]`: Partitions engines mutually exclusively into train and validation sets (zero engine overlap) and fits scaler exclusively on train units; short sequences are left/edge-padded to `window_size`.
- `[models_mlp.py:DeepMLP]`: Requires 4 hidden layers `(256, 128, 64, 32)` with ReLU; `compute_l2_loss` applies L2 penalty only to `fc2` and `fc3`.
- `[models_recurrent.py]`: Recurrent dropout is `0.0` if `num_layers <= 1`.
- `[models_optional.py:Conv1DModel.forward]`: Permutes input from `[Batch, 30, Features]` to `[Batch, Features, 30]`.
- `[metrics_evaluation.py:compute_nasa_phm_score]`: Applies asymmetric penalty `exp(d/10) - 1` for late predictions (`d >= 0`) and `exp(-d/13) - 1` for early predictions (`d < 0`).
- `[monte_carlo_engine.py:MonteCarloDegradationEngine]`: Enforces `n_simulations >= 1000`, monotonic wear (`decay >= 0.1`), `failure_cycle >= current_cycle`, and `P10 <= P50 <= P90`.
- `[monte_carlo_engine.py:generate_fleet_status]`: Health percentage is bounded in `[3.0, 100.0]` and status codes are in `{0, 1, 2}`.

## Side Effects
- `[data_pipeline.py]`, `[dataset_generator.py]`: Read raw C-MAPSS text files from disk; mutate `KMeans` and `MinMaxScaler` internal state.
- `[dataset_generator.py]`, `[vanishing_gradient.py]`, `[monte_carlo_engine.py]`: Mutate global `np.random.seed` and/or `torch.manual_seed`.
- `[vanishing_gradient.py:plot_vanishing_gradient]`: Writes image file to disk if `save_path` is specified.
- `[metrics_evaluation.py:evaluate_model_performance]`: Sets model to eval mode and moves it in-place to target device.

## Verification
- Run: `pytest`
