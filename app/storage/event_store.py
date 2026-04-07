import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Any, Optional

class EventStore:
    def __init__(self, db_path: str = "data/hospital_events.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()
    
    def _init_db(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                step INTEGER,
                patient_id INTEGER,
                action TEXT,
                explanation TEXT,
                state_before TEXT,
                state_after TEXT,
                reward REAL,
                episode_id TEXT
            )
        """)
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_patient_step ON events(patient_id, step)")
        self.conn.commit()
    
    def log_event(self, step: int, patient_id: int, action: str, explanation: str,
                  state_before: Dict, state_after: Dict, reward: float, episode_id: str):
        self.conn.execute(
            """INSERT INTO events 
               (timestamp, step, patient_id, action, explanation, state_before, state_after, reward, episode_id)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (datetime.now().isoformat(), step, patient_id, action, explanation,
             json.dumps(state_before), json.dumps(state_after), reward, episode_id)
        )
        self.conn.commit()
    
    def get_patient_timeline(self, patient_id: int, episode_id: Optional[str] = None):
        if episode_id:
            cur = self.conn.execute(
                "SELECT step, action, explanation, reward FROM events WHERE patient_id=? AND episode_id=? ORDER BY step",
                (patient_id, episode_id)
            )
        else:
            cur = self.conn.execute(
                "SELECT step, action, explanation, reward FROM events WHERE patient_id=? ORDER BY step",
                (patient_id,)
            )
        return cur.fetchall()
    
    def get_episode_events(self, episode_id: str):
        cur = self.conn.execute("SELECT * FROM events WHERE episode_id=? ORDER BY step", (episode_id,))
        return cur.fetchall()
    
    def close(self):
        self.conn.close()