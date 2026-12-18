
Part 1: Weeks 1–2 Execution Breakdown (~8–9 hrs/week)


Week 1: PyTorch Autograd, Tensors & Reproducible Training Loop

- Tue Evening (2 hrs) — Core Mechanics:
	- Watch Andrej Karpathy’s The spelled-out intro to neural networks and backpropagation: building micrograd (skip basic Python setup; focus on computational graphs and gradient flow).
	- Set up a clean local Python environment (uv or poetry, torch, scikit-learn, mlflow, pytest) and create a fresh GitHub repo: clinical-ml-harness.
- Thu Evening (2 hrs) — PyTorch 2.x Data & Training Abstractions:
	- Work through the official PyTorch tutorials on torch.utils.data.Dataset / DataLoader and nn.Module.
	- Read Chapter 1–2 of Chip Huyen’s Designing Machine Learning Systems (framing ML systems vs. traditional software engineering).
- Saturday Morning (4–5 hrs) — Hands-On Build:
	- Download the UCI Heart Disease or MIMIC-IV Clinical Database Demo tabular dataset.
	- Write a deterministic, config-driven PyTorch MLP training script (using YAML/Hydra configs and fixed random seeds—no Jupyter notebooks).
	- Add a pytest unit test that verifies patient-level train/val/test split integrity (asserting zero patient ID overlap between splits) and shape assertions on a single forward pass.

Week 2: Clinical Metrics, Class Imbalance & Experiment Tracking

- Tue Evening (2 hrs) — Why Accuracy Fails in Medicine:
	- Study clinical classification metrics: AUROC, Precision-Recall AUC (PR-AUC), Sensitivity/Specificity at fixed clinical thresholds, and Probability Calibration (Brier score / reliability curves).
	- Implement weighted loss (BCEWithLogitsLoss(pos_weight=...)) to handle imbalanced clinical outcomes.
- Thu Evening (2 hrs) — Experiment Tracking & Baselines:
	- Read Chapter 3–4 of Designing Machine Learning Systems (data engineering and feature fundamentals).
	- Integrate local MLflow (or Weights & Biases) tracking into your Week 1 repo to log hyperparameters, ROC/PR curves, and model artifacts.
- Saturday Morning (4–5 hrs) — Hands-On Build:
	- Train a LightGBM / XGBoost baseline alongside your PyTorch MLP on the exact same patient-stratified folds.
	- Generate an automated Markdown/JSON evaluation summary comparing both models across AUROC, PR-AUC, and calibration error, and commit your clean README + CI workflow (GitHub Actions running pytest + ruff).
