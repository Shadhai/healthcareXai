# 🏥 Clinical Command – AI Healthcare Monitoring System

**Team Titans – Meta PyTorch OpenEnv Hackathon**

A production‑ready, explainable multi‑patient healthcare simulation where an AI agent monitors vital signs, allocates limited hospital resources (doctors, ICU beds), and explains every decision in plain English.

---

## 📖 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [Installation](#installation)
- [Usage](#usage)
  - [CLI Grader (OpenEnv)](#cli-grader-openenv)
  - [Gradio Dashboard](#gradio-dashboard)
  - [Docker Deployment](#docker-deployment)
- [Tasks & Grading](#tasks--grading)
- [Agent Decision Logic](#agent-decision-logic)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)
- [License](#license)

---

## Overview

This project simulates a real‑time hospital environment where an AI agent (rule‑based + optional ML) monitors **1–5 patients**, each with five vital signs:
- Heart rate (HR)
- Blood pressure (BP – systolic/diastolic)
- Oxygen saturation (SpO₂)
- Activity level (1–5)
- Medication adherence (0–1)

The hospital has **limited resources**:
- Doctors (2–5, depending on task difficulty)
- ICU beds (2–10)

The agent chooses from **six discrete actions**:
- `do_nothing`
- `send_reminder` (improves adherence)
- `recommend_rest` (lowers activity & HR)
- `alert_caregiver` (escalates without consuming resources)
- `allocate_doctor` (requires a doctor; improves HR & O₂)
- `assign_icu_bed` (requires an ICU bed; significantly improves O₂)

Every action is accompanied by a **human‑readable explanation** (e.g., *"🚨 CRITICAL: Patient 2 – O₂=86%, doctor allocated"*).

---

## Features

| Feature | Description |
|---------|-------------|
| **OpenEnv compliant** | Implements `reset()`, `step()`, `state()`; uses Pydantic models; includes `openenv.yaml` |
| **3 difficulty tasks** | Easy (single patient, reminders), Medium (2 patients, stability), Hard (4 patients, 2 doctors, 2 ICU beds) |
| **Explainable AI** | Natural‑language reasons for every action, including trend detection (“HR rising 17 bpm/step”) |
| **Resource contention** | Doctors and ICU beds are shared; helping one patient may worsen others |
| **Random events** | Sudden spikes (10% chance) and non‑adherence events |
| **Patient history** | Tracks last 15 steps to calculate trends (rate of change) |
| **Full audit log** | SQLite database records every state, action, reward, and explanation |
| **Production UI** | Gradio dashboard with live simulation and batch evaluation |
| **Docker & HF Spaces** | Ready to deploy with one click |

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     User / Grader                           │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                   OpenEnv Interface                         │
│   reset()   step()   state()   openenv.yaml                │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                  Healthcare Environment                     │
│  • Patient vitals & history                                 │
│  • Resource Manager (doctors, ICU)                         │
│  • Transition engine (drift, random events)                │
│  • Reward calculator (normalized 0–1)                      │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Hybrid Agent                             │
│  • Rule‑based safety (critical patients first)             │
│  • Optional RandomForest model (non‑critical decisions)    │
│  • Explanation generator                                   │
└───────────────────────────┬─────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                   Event Store (SQLite)                      │
│  • Logs every state before/after                           │
│  • Stores actions, rewards, explanations                   │
└─────────────────────────────────────────────────────────────┘
```

---

## Installation

### Prerequisites
- Python 3.10 or 3.11
- Git

### Steps

```bash
# Clone the repository
git clone https://github.com/your-username/healthcare_monitor.git
cd healthcare_monitor

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
# or
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# (Optional) Train the ML model – skip if you want pure rule‑based agent
python -m app.agent.train_agent
```

---

## Usage

### CLI Grader (OpenEnv)

Run the complete evaluation (Easy, Medium, Hard tasks) and get a final score:

```bash
python inference.py
```

Example output:
```
[START] Healthcare Monitor - Optimized Evaluation

[STEP] Evaluating EASY task (5 episodes)...
✅ easy average score: 0.847

[STEP] Evaluating MEDIUM task (5 episodes)...
✅ medium average score: 0.904

[STEP] Evaluating HARD task (5 episodes)...
✅ hard average score: 0.816

==================================================
🏆 FINAL SCORE: 0.848
📈 GRADE: A
==================================================
[END] Evaluation complete
```

### Gradio Dashboard

Launch the interactive web UI:

```bash
python -m app.demo
```

Then open `http://127.0.0.1:7860` in your browser.  
- **Live Simulation** tab: adjust number of patients, task difficulty, click *Reset* then *AI Step* repeatedly. Watch patient cards update, resource bar change, and the agent explain each decision.
- **Evaluation** tab: click *Run Full Evaluation* to see batch results.

To get a public link (for judges), set `share=True` in `demo.launch()`.

### Docker Deployment

```bash
docker build -t healthcare-monitor .
docker run -p 8000:8000 healthcare-monitor
```

Then open `http://localhost:8000` (Gradio dashboard will be served).  
For Hugging Face Spaces, create a new Space with Docker SDK and upload the repository.

---

## Tasks & Grading

| Task | Patients | Doctors | ICU Beds | Max Steps | Weight in Final Score |
|------|----------|---------|----------|-----------|----------------------|
| Easy | 1 | 5 | 10 | 50 | 20% |
| Medium | 2 | 3 | 5 | 75 | 30% |
| Hard | 4 | 2 | 2 | 100 | 50% |

### Reward Function (per patient, normalized 0–1)

- **+1.0** – Patient stabilized (all vitals in safe zone)
- **+0.5** – Correct prioritisation (acted on a critical patient)
- **+0.3** – Early detection (prevented a spike)
- **-1.0** – Patient became critical
- **-2.0** – Patient died

Global reward = average over all patients.

### Grader Metrics

- **Survival rate** – percentage of patients alive at episode end
- **Correct actions** – agent chose appropriate action for the situation
- **Response time** – steps taken to resolve a critical event (Hard task only)

Final score = weighted sum of task scores → grade (A+ to D).

---

## Agent Decision Logic

The agent follows a **clear priority order**:

1. **Critical patients** – any patient with:
   - Oxygen < 90% **OR**
   - Heart rate > 120 **OR**
   - Heart rate < 50 **OR**
   - Systolic BP > 160  
   → **Allocate doctor** (if available)  
   → **Assign ICU bed** (if no doctor)  
   → **Alert caregiver** (if no resources)

2. **Low medication adherence** (<0.5) → `send_reminder`

3. **Over‑exertion** (activity > 4 and HR > 100) → `recommend_rest`

4. **Preventive care** (Hard task, O₂ < 92% and doctors > 1) → `allocate_doctor`

5. **Default** → `do_nothing`

### Role of the Trained ML Model (Optional)

The RandomForest model is **only used when no patient is critical**. It helps with borderline cases (e.g., deciding between reminder and rest). If the model fails to load, the agent falls back to the rules above – the system remains fully functional.

To train the model:
```bash
python -m app.agent.train_agent
```

Then the agent will print “ML recommendation” in the explanation when the model is used.

---

## Project Structure

```
healthcare_production/
├── app/
│   ├── __init__.py
│   ├── demo.py                  # Gradio dashboard
│   ├── env/
│   │   ├── healthcare_env.py    # Core environment (step, reset, reward)
│   │   ├── patient.py           # PatientState dataclass
│   │   └── resource_manager.py  # Doctor/ICU allocation with priority queue
│   ├── models/
│   │   ├── state_models.py      # Pydantic models for OpenEnv
│   │   └── patient_history.py   # 15‑step history & trend calculation
│   ├── storage/
│   │   └── event_store.py       # SQLite audit log
│   ├── agent/
│   │   ├── hybrid_agent.py      # Decision logic (rules + optional ML)
│   │   └── train_agent.py       # Train RandomForest on simulated data
│   ├── tasks/
│   │   ├── easy_task.py
│   │   ├── medium_task.py
│   │   └── hard_task.py
│   └── graders/
│       └── grader.py            # Multi‑task evaluator
├── data/                        # SQLite databases (auto‑created)
├── models_saved/                # Trained ML model (auto‑created)
├── inference.py                 # OpenEnv CLI grader
├── openenv.yaml                 # OpenEnv configuration
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'joblib'`
```bash
pip install joblib scikit-learn
```

### `ValueError: numpy.dtype size changed` (binary incompatibility)
```bash
pip uninstall numpy scikit-learn -y
pip install numpy scikit-learn
```

### Agent never allocates ICU bed
- Doctors are always available. To see ICU allocation, temporarily set `ResourceManager(0, 2)` in `healthcare_env.py` (hard task reset).

### Gradio UI shows white text on white background
The final `demo.py` uses explicit dark text (`#1e293b`) on white backgrounds – no invisible text. If you still see issues, clear browser cache or use the version from the final answer.

### Model fails to load
The agent automatically falls back to pure rules. The system works perfectly without the model.

---

## License

MIT – free to use, modify, and distribute.

---

**Built with ❤️ for the Meta PyTorch OpenEnv Hackathon.**  
**Team Titans – We build AI that saves lives.** 🏆
