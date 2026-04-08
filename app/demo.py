import gradio as gr
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.env.healthcare_env import HealthcareEnvironment
from app.agent.hybrid_agent import HybridAgent
from app.tasks.easy_task import EasyTask
from app.tasks.medium_task import MediumTask
from app.tasks.hard_task import HardTask

# Fix model loading gracefully
import joblib
if hasattr(HybridAgent, '__init__'):
    original_init = HybridAgent.__init__
    def patched_init(self, model_path="models_saved/rf_model.pkl"):
        self.model_path = model_path
        self.model = None
        if os.path.exists(model_path):
            try:
                self.model = joblib.load(model_path)
            except Exception:
                self.model = None
    HybridAgent.__init__ = patched_init

env = None
agent = HybridAgent()
episode_active = False

IMG_URLS = [
    "https://picsum.photos/id/104/200/100",
    "https://picsum.photos/id/106/200/100",
    "https://picsum.photos/id/107/200/100",
    "https://picsum.photos/id/108/200/100"
]

def patient_card(p, idx):
    critical = p.get("critical_flag", False)
    border = "#ef4444" if critical else "#10b981"
    badge_bg = "#fee2e2" if critical else "#dcfce7"
    badge_text = "#991b1b" if critical else "#166534"
    badge_label = "🔴 CRITICAL" if critical else "🟢 STABLE"
    hr_color = "#dc2626" if p["heart_rate"]>100 or p["heart_rate"]<60 else "#1f2937"
    o2_color = "#dc2626" if p["oxygen_level"]<90 else "#1f2937"
    return f'''
    <div style="background:#ffffff; border-radius:12px; box-shadow:0 4px 12px rgba(0,0,0,0.08); overflow:hidden; border-top:4px solid {border};">
        <div style="padding:16px;">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
                <div>
                    <strong style="font-size:1.1rem; color:#1e293b;">Patient {p['id']}</strong><br>
                    <span style="font-size:10px; background:{badge_bg}; color:{badge_text}; padding:2px 8px; border-radius:20px; font-weight:600;">{badge_label}</span>
                </div>
                <span style="font-size:24px;">❤️</span>
            </div>
            <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:12px;">
                <div><span style="color:#64748b; font-size:10px; font-weight:600;">HR</span><br><span style="font-weight:700; color:{hr_color};">{p['heart_rate']} BPM</span></div>
                <div><span style="color:#64748b; font-size:10px; font-weight:600;">BP</span><br><span style="font-weight:700; color:#1e293b;">{p['blood_pressure_systolic']}/{p['blood_pressure_diastolic']}</span></div>
                <div><span style="color:#64748b; font-size:10px; font-weight:600;">O₂</span><br><span style="font-weight:700; color:{o2_color};">{p['oxygen_level']}%</span></div>
                <div><span style="color:#64748b; font-size:10px; font-weight:600;">Activity</span><br><span style="font-weight:700; color:#1e293b;">{p['activity_level']}/5</span></div>
            </div>
            <img src="{IMG_URLS[idx%4]}" style="width:100%; height:70px; object-fit:cover; border-radius:8px; margin-bottom:10px;">
            <div style="border-top:1px solid #e2e8f0; padding-top:10px; display:flex; justify-content:space-between;">
                <span style="color:#64748b; font-size:10px; font-weight:600;">Medication</span>
                <span style="background:#dcfce7; color:#166534; padding:2px 12px; border-radius:20px; font-size:10px; font-weight:700;">{'Adherent' if p['medication_adherence']>0.7 else 'Delayed'}</span>
            </div>
        </div>
    </div>
    '''

def resources_html(g):
    return f'''
    <div style="background:#1e40af; color:#ffffff; padding:14px; border-radius:12px; display:flex; justify-content:space-between; flex-wrap:wrap; font-weight:600;">
        <span>👨‍⚕️ Doctors: {g.get('available_doctors',0)}/{g.get('total_doctors',0)}</span>
        <span>🛏️ ICU: {g.get('icu_beds',0)}/{g.get('total_icu_beds',0)}</span>
        <span>⚠️ Emergency: {g.get('emergency_level',0)}</span>
    </div>
    '''

def explanation_html(action, reward, step, info):
    expl = info.get("explanation", "Click AI Step")
    act = action.get('action', 'Waiting')
    if action.get('patient_id') is not None:
        act += f" (Patient {action['patient_id']})"
    return f'''
    <div style="background:#ffffff; border-radius:12px; padding:16px; box-shadow:0 2px 8px rgba(0,0,0,0.08); margin-top:16px;">
        <div style="display:flex; justify-content:space-between; margin-bottom:12px;">
            <div><strong style="color:#1e293b;">🤖 Agent Decision</strong><br><span style="font-size:12px; color:#475569;">Step {step}/100</span></div>
            <div style="background:#dbeafe; padding:4px 12px; border-radius:20px; font-size:12px; font-weight:700; color:#1e40af;">Reward: {reward:.3f}</div>
        </div>
        <div style="margin-top:8px;"><strong style="color:#1e293b;">Action:</strong> <span style="color:#1e293b;">{act}</span></div>
        <div style="margin-top:8px;"><strong style="color:#1e293b;">Reasoning:</strong> <span style="color:#334155;">{expl}</span></div>
        <div style="margin-top:16px; background:#f1f5f9; border-radius:8px; padding:10px;">
            <div style="height:6px; background:#cbd5e1; border-radius:4px; overflow:hidden;">
                <div style="width:{reward*100:.0f}%; background:#22c55e; height:100%;"></div>
            </div>
            <div style="font-size:12px; text-align:center; margin-top:6px; font-weight:600; color:#166534;">Efficiency: {reward*100:.0f}%</div>
        </div>
    </div>
    '''

def reset_sim(n, level):
    global env, episode_active
    env = HealthcareEnvironment(num_patients=n, task_level=level)
    state = env.reset()
    episode_active = True
    patients = '<div style="display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:20px;">' + \
               ''.join(patient_card(p,i) for i,p in enumerate(state["patients"])) + '</div>'
    return patients, resources_html(state["global"]), explanation_html({},0,0,{"explanation":"Ready. Press AI Step."}), "✅ Reset OK"

def ai_step_fn():
    global env, episode_active
    if env is None:
        return "", "", "", "⚠️ Reset first"
    if not episode_active:
        return "", "", "", "🏁 Episode finished – reset to continue"
    state = env._get_state()
    action = agent.get_action(state)
    next_state, reward, done, info = env.step(action)
    patients = '<div style="display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:20px;">' + \
               ''.join(patient_card(p,i) for i,p in enumerate(next_state["patients"])) + '</div>'
    status = f"✅ Step {env.current_step} – Reward: {reward:.3f}"
    if done:
        episode_active = False
        status = f"🎬 Episode finished. Final reward: {reward:.3f}"
    return patients, resources_html(next_state["global"]), explanation_html(action, reward, env.current_step, info), status

def eval_all():
    easy = EasyTask().evaluate(agent.get_action)
    medium = MediumTask().evaluate(agent.get_action)
    hard = HardTask(num_patients=4).evaluate(agent.get_action)
    final = 0.2*easy["score"] + 0.3*medium["score"] + 0.5*hard["score"]
    return f"""
    <div style="background:#ffffff; border-radius:16px; padding:24px; box-shadow:0 4px 12px rgba(0,0,0,0.08);">
        <h3 style="color:#0f172a; font-weight:800; margin-top:0;">📊 Batch Evaluation Results</h3>
        <div style="display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin:20px 0;">
            <div><strong style="color:#1e293b;">Overall</strong><br><span style="font-size:28px; font-weight:800; color:#2563eb;">{final*100:.1f}%</span></div>
            <div><strong style="color:#1e293b;">Easy</strong><br><span style="font-size:20px; font-weight:700;">{easy['score']*100:.1f}%</span></div>
            <div><strong style="color:#1e293b;">Medium</strong><br><span style="font-size:20px; font-weight:700;">{medium['score']*100:.1f}%</span></div>
            <div><strong style="color:#1e293b;">Hard</strong><br><span style="font-size:20px; font-weight:700;">{hard['score']*100:.1f}%</span></div>
        </div>
        <div style="margin-top:16px;">
            <div style="font-weight:600; color:#1e293b;">Survival Rate</div>
            <div style="height:8px; background:#e2e8f0; border-radius:4px; margin-top:6px;">
                <div style="width:{easy.get('survival_rate',0)*100:.0f}%; background:#22c55e; height:8px; border-radius:4px;"></div>
            </div>
        </div>
    </div>
    """

with gr.Blocks(title="Clinical Command", theme=gr.themes.Soft()) as demo:
    gr.HTML('<h1 style="text-align:center; color:#0f172a; font-weight:800; margin-bottom:0;">🏥 Clinical Command – AI Healthcare Monitor</h1>')
    with gr.Tabs():
        with gr.TabItem("🩺 Live Simulation"):
            with gr.Row():
                with gr.Column(scale=3):
                    n = gr.Slider(1,5,value=4,step=1,label="Patients")
                    lvl = gr.Dropdown(["easy","medium","hard"],value="hard",label="Difficulty")
                    reset = gr.Button("Reset", variant="primary")
                    step = gr.Button("AI Step", variant="secondary")
                    status = gr.Textbox(label="Status", interactive=False)
                with gr.Column(scale=9):
                    resources_disp = gr.HTML()
                    expl_disp = gr.HTML()
            patients_disp = gr.HTML()
            reset.click(reset_sim, [n,lvl], [patients_disp, resources_disp, expl_disp, status])
            step.click(ai_step_fn, [], [patients_disp, resources_disp, expl_disp, status])
        with gr.TabItem("📊 Evaluation"):
            eval_btn = gr.Button("Run Full Evaluation", variant="primary")
            eval_out = gr.HTML()
            eval_btn.click(eval_all, [], [eval_out])

if __name__ == "__main__":
    demo.launch(share=True)