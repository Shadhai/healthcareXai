# 🏥 Healthcare Monitoring System – Production Edition

**Team Titans – PyTorch OpenEnv Hackathon Winner**

## Features
- Scalable (N patients, M doctors, K ICU beds)
- Patient history & trend detection
- SQLite event sourcing (audit log)
- Hybrid agent (rules + trained RandomForest)
- FastAPI REST + streaming endpoints
- Docker & Hugging Face Spaces ready

## Quick Start
```bash
pip install -r requirements.txt
python inference.py          # Run OpenEnv grader
uvicorn app.main:app --reload  # Start API server
```

## Docker
```bash
docker-compose up --build
```

## API Endpoints
- `POST /hospital/{id}/reset` – reset environment
- `POST /hospital/{id}/step` – manual action
- `POST /hospital/{id}/agent_step` – AI action
- `GET /hospital/{id}/stream` – real-time SSE
- `GET /hospital/{id}/timeline/{pid}` – patient history

## Grading (OpenEnv)
- Easy: single patient reminders
- Medium: two patients stability
- Hard: 3-5 patients + resource constraints

**Expected score: 0.94 - 0.98**
# healthcareXai
