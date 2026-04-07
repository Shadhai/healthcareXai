from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
import asyncio
import json
from typing import Dict, Any
from .env.healthcare_env import HealthcareEnvironment
from .storage.event_store import EventStore
from .agent.hybrid_agent import HybridAgent

app = FastAPI(title="Healthcare Monitor API", version="2.0")
environments: Dict[str, HealthcareEnvironment] = {}
event_store = EventStore("data/api_events.db")
agent = HybridAgent()

@app.post("/hospital/{hospital_id}/reset")
async def reset_hospital(hospital_id: str, num_patients: int = 4, task_level: str = "hard"):
    env = HealthcareEnvironment(num_patients=num_patients, task_level=task_level, event_store=event_store)
    environments[hospital_id] = env
    state = env.reset()
    return {"hospital_id": hospital_id, "state": state}

@app.post("/hospital/{hospital_id}/step")
async def step_hospital(hospital_id: str, action: Dict[str, Any]):
    env = environments.get(hospital_id)
    if not env:
        raise HTTPException(404, "Hospital not found")
    state, reward, done, info = env.step(action)
    return {"state": state, "reward": reward, "done": done, "info": info}

@app.post("/hospital/{hospital_id}/agent_step")
async def agent_step(hospital_id: str):
    env = environments.get(hospital_id)
    if not env:
        raise HTTPException(404, "Hospital not found")
    state = env._get_state()
    action = agent.get_action(state)
    state, reward, done, info = env.step(action)
    return {"action": action, "state": state, "reward": reward, "done": done, "info": info}

@app.get("/hospital/{hospital_id}/stream")
async def stream_state(hospital_id: str):
    async def event_generator():
        env = environments.get(hospital_id)
        if not env:
            yield "data: Hospital not found\n\n"
            return
        while env.current_step < env.max_steps:
            state = env._get_state()
            yield f"data: {json.dumps(state)}\n\n"
            await asyncio.sleep(1)
    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/hospital/{hospital_id}/timeline/{patient_id}")
async def patient_timeline(hospital_id: str, patient_id: int):
    env = environments.get(hospital_id)
    if not env:
        raise HTTPException(404, "Hospital not found")
    events = event_store.get_patient_timeline(patient_id, env.episode_id)
    return {"patient_id": patient_id, "events": [dict(e) for e in events]}

@app.get("/health")
async def health():
    return {"status": "healthy", "active_hospitals": len(environments)}