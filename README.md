# AI Credit Underwriting Platform

> Production-ready AI-powered credit underwriting system with fairness-aware ML,
> explainable decisions, rule-based pre-screening, manual review workflow,
> and real-time drift monitoring.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-green)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0-orange)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)


---

## What this project does

Real banks don't approve or reject loan applications with a single yes/no model.
They run applicants through a deterministic rule engine first, score eligible
applicants with a fairness-constrained ML model, generate a per-applicant SHAP
explanation for every decision, route borderline cases to a manual review queue,
and continuously monitor the model for data drift and performance degradation.

This project replicates that full pipeline end-to-end.

---

## Features

| Layer | What it does |
|---|---|
| Rule engine | Hard gates — KYC, age, blacklist, bankruptcy, FOIR — before ML runs |
| Fairness-aware model | LightGBM + SMOTE + fairlearn demographic parity constraint |
| Explainability | SHAP waterfall per applicant with human-readable loan officer report |
| JWT auth + RBAC | Four roles: Applicant, Loan Officer, Risk Analyst, Admin |
| Manual review queue | Medium-risk cases routed to officers with override + audit trail |
| Audit logging | Append-only, immutable event trail — every decision stored |
| Drift monitoring | Evidently AI PSI reports — data, prediction, and concept drift |
| Full deployment | Docker Compose — FastAPI + PostgreSQL + Redis + NGINX + MLflow |

---

## System Architecture

```mermaid
flowchart TD

A[Applicant] --> B[JWT Authentication]
B --> C[NGINX]
C --> D[FastAPI]

D --> E[Rule Engine]

E -->|Pass| F[Feature Pipeline]
E -->|Fail| X[Reject]

F --> G[LightGBM Risk Model]
G --> H[SHAP Explainability]

H --> I{Risk Level}

I -->|Low| J[Auto Approve]
I -->|Medium| K[Manual Review]
I -->|High| L[Reject]

J --> M[Audit Log]
K --> M
L --> M

M --> N[(PostgreSQL)]

N --> O[Evidently AI Drift Monitoring]
```
---

## Tech stack

**Backend**: FastAPI · Pydantic v2 · SQLAlchemy · PostgreSQL · Redis · NGINX

**ML**: LightGBM · scikit-learn · imbalanced-learn · fairlearn · SHAP · Optuna

**MLOps**: MLflow · Evidently AI

**Dashboard**: Streamlit · Plotly

**Deployment**: Docker · Docker Compose · GitHub Actions

---

## Project Structure

```text
ai-credit-underwriting-platform/
│
├── data/
│   └── generate.py
│
├── models/
│   ├── features.py
│   ├── train.py
│   └── explain.py
│
├── rules/
│   └── engine.py
│
├── api/
│   ├── auth.py
│   ├── schemas.py
│   ├── main.py
│   ├── audit.py
│   └── review.py
│
├── db/
│   └── models.py
│
├── monitoring/
│   └── drift.py
│
├── dashboard/
│   └── app.py
│
├── deployment/
│   ├── Dockerfile
│   ├── Dockerfile.dashboard
│   ├── docker-compose.yml
│   ├── nginx.conf
│   ├── proxy_params.conf
│   └── init_db.sql
│
├── tests/
│
├── requirements.txt
├── README.md
└── .gitignore
```
---

## Quickstart (local)

**Prerequisites**: Python 3.11, pip

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/ai-credit-underwriting-platform.git
cd ai-credit-underwriting-platform

# 2. Virtual environment
python3.11 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate data
python data/generate.py

# 5. Train model (~10 min)
python models/train.py

# 6. Start API
uvicorn api.main:app --reload --port 8000

# 7. Start dashboard (new terminal)
streamlit run dashboard/app.py
```

Open `http://localhost:8501` and log in with `officer@example.com` / `password123`.

---

## Quickstart (Docker)

**Prerequisites**: Docker Desktop

```bash
git clone https://github.com/YOUR_USERNAME/ai-credit-underwriting-platform.git
cd ai-credit-underwriting-platform/deployment

docker compose up -d --build
```

| Service | URL |
|---|---|
| Dashboard | http://localhost/dashboard |
| API docs | http://localhost/docs |
| MLflow | http://localhost:5000 |

---

## API endpoints

| Method | Endpoint | Role required | Description |
|---|---|---|---|
| `POST` | `/auth/login` | Public | Get JWT token |
| `POST` | `/apply` | Applicant | Submit loan application |
| `POST` | `/score/{id}` | Officer+ | Run rule engine + ML scoring |
| `GET` | `/application/{id}` | Applicant (own) / Officer+ | Status check |
| `GET` | `/explanation/{id}` | Applicant (own) / Officer+ | SHAP report |
| `POST` | `/manual-review` | Officer, Admin | Override ML decision |
| `GET` | `/audit/{id}` | Analyst, Admin | Full audit trail |
| `GET` | `/metrics` | Analyst, Admin | Portfolio metrics |
| `GET` | `/health` | Public | Health check |

---

## Demo accounts

| Email | Password | Role |
|---|---|---|
| applicant@example.com | password123 | Applicant |
| officer@example.com | password123 | Loan Officer |
| analyst@example.com | password123 | Risk Analyst |
| admin@example.com | password123 | Admin |

---

## Key design decisions

**Why rules before ML?**
Deterministic rules are legally unambiguous and O(1). A bankruptcy check should never rely on a model score — it's a hard block. Rules eliminate ~8-12% of applications before the expensive ML pipeline runs.

**Why fairlearn?**
Raw LightGBM trained on historical lending data learns historical biases. The `ExponentiatedGradient` with demographic parity constraint reduces the gender approval rate gap from ~18pp to ~4pp without meaningful AUC loss.

**Why SHAP?**
RBI guidelines require that every declined applicant receives a reason. SHAP satisfies local accuracy, consistency, and missingness — the three properties that make it legally defensible. LIME doesn't satisfy consistency.

**Why separate rule engine, ML, and manual review?**
These three stages serve different purposes: eligibility (rules), risk quantification (ML), and human judgment under uncertainty (manual review). Mixing them creates a system that's harder to audit, harder to debug, and harder to explain to regulators.

**Why no automatic retraining?**
Automatic retraining on drifted data can entrench a new bias or degrade fairness metrics. A human must verify the new distribution is clean before a new model goes live.

---

## Future improvements

- [ ] Real bureau data integration (CIBIL API)
- [ ] Multi-tenancy (separate rule configs per lender)
- [ ] Kubernetes deployment manifests
- [ ] A/B testing framework for model versions
- [ ] Email/SMS notifications for applicants
- [ ] React frontend replacing Streamlit

---
