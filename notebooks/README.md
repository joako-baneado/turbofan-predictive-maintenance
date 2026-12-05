# notebooks

## Overview
Contains the Colab/Jupyter notebook generator (`generate_colab_notebook.py`) and the generated end-to-end training & evaluation notebook (`TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb`) for turbofan RUL prediction.

## Interface
- `[generate_colab_notebook.py:create_markdown_cell]`: `create_markdown_cell(source: str) -> dict`
- `[generate_colab_notebook.py:create_code_cell]`: `create_code_cell(source: str) -> dict`
- `[generate_colab_notebook.py:build_notebook]`: `build_notebook()`
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:load_cmapss_file]`: `load_cmapss_file(filename)`
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:extract_feature_families]`: `extract_feature_families(df, is_train=True)`
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:create_temporal_sequences]`: `create_temporal_sequences(df, feature_cols, window_size=30)`
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:create_test_sequences]`: `create_test_sequences(df_test, rul_test_df, feature_cols, window_size=30)`
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:TurbofanDataset]`: `class TurbofanDataset(Dataset)`
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:DeepMLP]`: `class DeepMLP(nn.Module)`
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:train_model_pipeline]`: `train_model_pipeline(model, optimizer, train_loader, val_loader, epochs=15, is_mlp=False, use_l2=True)`
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:LSTMModel]`, `[GRUModel]`, `[SimpleRNNModel]`, `[Conv1DModel]`, `[MiniTransformerModel]`: `nn.Module` model architectures.
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:calculate_temporal_gradient_norms]`: `calculate_temporal_gradient_norms(model, sample_batch)`
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:evaluate_model_on_test]`: `evaluate_model_on_test(model, test_loader)`

## Invariants
- None

## Side Effects
- `[generate_colab_notebook.py:build_notebook]`: Writes generated JSON notebook to `TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb` and prints generation status to `stdout`.
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:np.random.seed]`, `[torch.manual_seed]`: Mutate global NumPy and PyTorch random seeds (`42`).
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:load_cmapss_file]`: Performs network HTTP requests via `pd.read_csv` to download C-MAPSS dataset files.
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:train_model_pipeline]`: Performs neural network training mutating tensor parameters on CUDA/CPU.
- `[TF_Mantenimiento_Predictivo_Turbinas_UPC.ipynb:os.makedirs]`, `[torch.save]`: Creates `../models` directory and saves `../models/best_lstm_model.pt`.

## Verification
- Run: `pytest`
