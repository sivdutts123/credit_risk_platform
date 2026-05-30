# AI-Powered Credit Risk Intelligence Platform

An end-to-end production-grade intelligent platform built with Streamlit and Python to predict loan default risks using the Home Credit Default Risk dataset. This system integrates robust Machine Learning, Explainable AI (XAI), and a natural language Talk-to-Data conversational interface.

---

## 🏛️ Architecture Overview
The platform strictly adheres to a modular, decoupled software engineering layer design:
- `src/data/`: Handles data ingestion, table joining, and optimized cleaning/preprocessing pipelines.
- `src/ml/`: Houses predictive model training execution scripts and target variable evaluations.
- `src/talk_to_data/`: Contains prompt-engineered templates and LLM integration modules for natural language interaction.
- `src/utils/`: Unified logger configurations, configuration setups, and system-level utility helpers.
- `sql/`: Contains baseline relational schema definition controls (`schema.sql`).

---

## 🚀 Quick Setup & Run Instructions

### Prerequisites
- Python 3.10+
- Virtual Environment tool (`venv`)

### Local Deployment
Activate your existing project virtual environment and launch the platform services natively:

```bash
# 1. Activate the environment
.\venv\Scripts\Activate.ps1

# 2. Install required enterprise libraries
pip install -r requirements.txt

# 3. Fire up the dashboard web application
streamlit run app.py
