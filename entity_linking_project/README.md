# Entity Linking Project

This project provides an interactive comparison between **SpEL** and **ReFinED** entity linking models using both **Dash** and **Streamlit-based** applications. **TAGME** is used as the **ground truth benchmark** for evaluation.

---

## 📌 Overview

- **Entity Linking**: Maps textual mentions to structured knowledge base entities.
- **Models Used**: SpEL (Structured Prediction for Entity Linking) and ReFinED (Efficient Entity Disambiguation).
- **Interactive UI**: Users can input text, evaluate entity linking outputs, and visualize **precision, recall, and F1-score** comparisons.
- **Benchmarking**: **TAGME** is used as the **ground truth dataset** for evaluation.

---

🚀 How to Run

1️⃣ Running the Dash App
To start the **Dash-based** application, navigate to the project directory and execute:


python -m app.main


2️⃣ Running the Streamlit App

To start the Streamlit-based application, navigate to the project directory and execute:

streamlit run app/compare_models.py


🔧 Requirements

🔹 TAGME API Key
To use the TAGME API, ensure you add your TAGME API token in the appropriate configuration file.

Path: entity_linking_project/app/api/tagme_api.py
Action: Replace "your_tagme_api_token" with your actual TAGME token.


🔹 SpEL Model Checkpoints
Ensure the following SpEL model checkpoint files are available in the correct directory:

Path: entity_linking_project/app/spel/SpEL/.checkpoints/
Files Required:
spel-base-step-1.pt
spel-base-step-2.pt
spel-base-step-3.pt
spel-base-step-3-500K.pt
You can download these model checkpoints from the official SpEL repository:
🔗 SpEL GitHub Repository


🔹 Required Dataset Files
Ensure the following dataset files are available for training and evaluation:

📂 AIDA-YAGO2 Dataset for SpEL

Path: entity_linking_project/app/spel/SpEL/resources/data/
File: AIDA-YAGO2-dataset.tsv
📂 AIDA CoNLL Dataset for ReFinED



 Features

✅ Interactive UI: Evaluate and compare SpEL and ReFinED models in real-time.
✅ Entity Linking Comparisons: Visualize entity linking outputs for different models.
✅ Performance Metrics: Precision, Recall, and F1-Score comparisons based on TAGME Ground Truth.
✅ Multiple Datasets: Supports AIDA CoNLL and AIDA-YAGO2 datasets.
✅ Two Deployments: Available via Dash (Flask-based) and Streamlit.
