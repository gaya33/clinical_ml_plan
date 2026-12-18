# clinical_ml_plan

1. Build ML engineering muscle memory.
	• Learn PyTorch, experiment tracking (Weights & Biases / MLflow), and model serving (FastAPI, ONNX, Triton, or vLLM) rather than just Jupyter notebooks.
	• Frame your value around productionizing, testing, scaling, and observing ML systems.


Months 1–2: PyTorch & Modern ML Engineering Foundations

Goal: Understand how neural networks train, debug gradient/data issues, and write clean, modular PyTorch instead of messy notebooks.
• Core Curriculum (~8–10 hrs/wk):
	• Work through Andrej Karpathy’s Neural Networks: Zero to Hero (builds backpropagation, MLP, CNN, and Transformer mechanics from scratch in Python/PyTorch).
	• Complete the official PyTorch 2.x Tutorials focusing on Dataset/DataLoader optimization, mixed precision (torch.amp), and torch.compile.
	• Read Chip Huyen’s Designing Machine Learning Systems (Chapters 1–6) to map ML concepts directly onto your existing distributed systems mental model.
• Mini-Build (Month 2):
	• Train a baseline tabular clinical risk classifier (e.g., on the MIMIC-IV demo or UCI Heart Disease / Sepsis dataset) using PyTorch and XGBoost/LightGBM, tracked end-to-end in MLflow or Weights & Biases with deterministic seeds and config-driven runs (Hydra/YAML).

  
Months 3–4: Medical Imaging & Bio-Data Modeling (Direct UCD X984 Prep)

Goal: Master the exact data formats and architectures you will encounter in UCD X984’s Medical Image Analysis and Personalised Medicine modules.
• Core Curriculum (~8–10 hrs/wk):
	• Learn MONAI (Medical Open Network for AI—the industry-standard PyTorch framework for healthcare imaging) via the MONAI Bootcamp tutorials.
	• Understand medical data formats (DICOM and NIfTI via pydicom and nibabel), class imbalance handling, and clinical evaluation metrics (AUROC, PR-AUC, sensitivity/specificity at fixed operating points, calibration/Brier score—accuracy is largely useless in medicine).
	• Learn transfer learning and fine-tuning with Vision Transformers (ViTs), ResNets/DenseNets, and U-Net (the backbone of medical image segmentation).
• Mini-Build (Month 4):
	• Build a 2D/3D Chest X-Ray or MRI Segmentation/Classification pipeline using MONAI + PyTorch on a public dataset (e.g., NIH ChestX-ray14, MedMNIST, or BraTS). Include patient-level train/val/test splitting (preventing data leakage across scans from the same patient—a classic clinical ML interview question).

Months 5–6: Production ML Systems & Your Flagship Portfolio Repo

Goal: Build one Staff-grade, open-source engineering artifact that proves you can take a clinical model from raw data to monitored production inference.
• Core Curriculum (~8–10 hrs/wk):
	• Finish Designing Machine Learning Systems (Chapters 7–11: deployment, data distribution shifts, continual learning, and monitoring).
	• Learn model optimization & serving: export PyTorch models to ONNX Runtime or TorchScript, serve behind an async FastAPI or NVIDIA Triton microservice, and containerize with Docker.
	• Learn data & model validation: schema checks (Pandera or Great Expectations), drift detection (Evidently AI), and CI/CD regression gates for model metrics.

Flagship Portfolio Project (Months 5–6 Deliverable)

Build one polished, production-grade repository on GitHub (not three half-finished notebooks) to anchor your UCD X984 thesis pitch and future Staff ML interviews:
• Project Concept: Reproducible Clinical Imaging & Triage Inference Service (e.g., automated chest X-ray abnormality detection + uncertainty/calibration scoring).
• What Makes It "Staff-Level":
	1. Leak-Proof Ingestion & Validation Pipeline: Automated DICOM/image ingestion with patient-ID stratified splits, automated schema/corrupt-image checks, and reproducible dataset versioning (DVC).
	2. Modular Training & Evaluation Harness: Config-driven PyTorch/MONAI training with automated evaluation reports (ROC/PR curves, subgroup fairness slices by age/sex, calibration plots) that fail CI if metrics regress.
	3. Low-Latency Inference & Observability: Quantized/ONNX model served via FastAPI with batching, latency benchmarks (p50/p95/p99), audit logging (simulating HIPAA/GDPR clinical traceability), and automated input-drift alerts.

Weekly Schedule That Protects Your Day Job

• Tue & Thu evenings (2 hrs each): Theory, lectures, and reading.
• Saturday morning (4–5 hrs): Deep-work coding on your build/portfolio repo.
• Total: ~8–9 hours/week—matching the exact weekly cadence you will need once UCD X984 starts.
