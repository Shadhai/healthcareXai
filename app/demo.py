import gradio as gr
import pandas as pd
import numpy as np
import time
from typing import Dict, Any, List

# Import your project modules
from app.env.healthcare_env import HealthcareEnvironment
from app.agent.hybrid_agent import HybridAgent
from app.tasks.easy_task import EasyTask
from app.tasks.medium_task import MediumTask
from app.tasks.hard_task import HardTask

# Global instances
env = None
agent = HybridAgent()
episode_active = False
current_state = None

# Image URLs for patient cards (from your design)
IMG_URLS = [
    "https://lh3.googleusercontent.com/aida-public/AB6AXuBKIkBBDkEfpTwarAqZJXcluCDH7L-OUJTPX_dotykTaY72eljdoMRXi2u4rdZVtFp1b5GFDFbvGUye-z7bGCgVBfG72Zy0Ez7rWzj7StKnzCsuSzq9Pyh9W0Z_dJgqwWuka05HnqtST640X49jBvtvaU-Dlw47VAPGghiZ6H3H0bniyQ9zczEV9llI46GwHZmM8SUiU21Xot37bKm1UB5eBWe1zjl81LSXJNBW5feQRke3RiauL_ke3-1RjrVzUZGrYO0fAtEJLQk",
    "https://lh3.googleusercontent.com/aida-public/AB6AXuBsP5BHIuk4eVY352miMq4Iwt8FzWto5cicut83tjPge4YWftCzmq1rBlkxqfp_9ihY7YQ_ClwzVzGqOC1XHPvcttC66i4SMsR5tCSALwBkulO5Mfs3H9dy4Qo5p_yZKF1j_loqWtMQi21sEyMOvptMoLdDeYRd3qBsjgn7CYp8XBT9LnO4_CnYRbuVotz8kN2Xvh1G2LxQG7i0qUSoeTMl3D97kqpHT2H-8CKJfnbG78-HUTveQ93jUE3z4_SD_3Sdidaatl1kglc",
    "https://lh3.googleusercontent.com/aida-public/AB6AXuA6BG8D7vx99EThqXSnLqCOXCniqqTpXlE1VqqVU6DwxVUb2OJuDRXyYaI2_Li_JCdJ_sEmpFKOyVSR7olmQbmI6TmyfElr54L3rn6ekSzj48BrndXZRXki5Q7AKIJXXBoqpoQR9GLdQ4wRYMj2M1PCYzEcU0uyf5IXjM46QxXc_TvkVXQUkyjFvL8ovxPzf_6dLn8tVDLS-K-HaNaTBVV5tWOGxTQ0Wa9BFT3tGmUmjltqcnJewXMRFDempQgE1PQHZhQjQ7GA5oc",
    "https://lh3.googleusercontent.com/aida-public/AB6AXuBtvtjPhx1_yE_1tNeHvf71voY9msQXNT5_IvHzQ9pbgIayqfyQaK7pSmQljw4Igo8ahKfwjnRcPxaZ-C7VYNmLvOA9S4bKRca5e9MRfzFqoE5hnqhelHJfHZHbj3DjWQm9OdhjjRl6jmeL94yG7OLVzkMObj_A-dIjcqoR1svcD6NJe34LDiyq_b7uzTYQKQHRtXSiibOKCHo4-PsYpzoonpV1OjmLdgCJiyHKKa-6i8z7LO5DKrctMLRHTIPOUmYXS3DGoQaofTc"
]

def format_patient_card(patient: Dict, idx: int) -> str:
    critical = patient.get("critical_flag", False)
    border_color = "error" if critical else "secondary"
    status_text = "Critical Status" if critical else "Stable Status"
    status_color = "text-error" if critical else "text-secondary"
    hr_color = "text-error" if patient["heart_rate"] > 100 or patient["heart_rate"] < 60 else "text-on-surface"
    o2_color = "text-error" if patient["oxygen_level"] < 90 else "text-secondary"
    
    return f'''
    <div class="bg-white rounded-xl p-5 shadow-md border-t-4 border-{border_color} transition-all hover:-translate-y-1">
        <div class="flex justify-between items-start mb-4">
            <div>
                <h4 class="font-bold text-gray-800">ID: {patient['id']}</h4>
                <span class="text-[10px] font-bold uppercase {status_color}">{status_text}</span>
            </div>
            <span class="material-symbols-outlined text-{border_color} text-xl">monitor_heart</span>
        </div>
        <div class="grid grid-cols-2 gap-4 mb-6">
            <div>
                <p class="text-[9px] font-bold text-gray-500 uppercase">Heart Rate</p>
                <div class="flex items-end gap-1">
                    <span class="text-xl font-extrabold {hr_color}">{patient['heart_rate']}</span>
                    <span class="text-[10px] text-gray-500 pb-1">BPM</span>
                </div>
            </div>
            <div>
                <p class="text-[9px] font-bold text-gray-500 uppercase">Blood Pressure</p>
                <div class="flex items-end gap-1">
                    <span class="text-xl font-extrabold">{patient['blood_pressure_systolic']}/{patient['blood_pressure_diastolic']}</span>
                </div>
            </div>
            <div>
                <p class="text-[9px] font-bold text-gray-500 uppercase">O2 Level</p>
                <div class="flex items-end gap-1">
                    <span class="text-xl font-extrabold {o2_color}">{patient['oxygen_level']}</span>
                    <span class="text-[10px] text-gray-500 pb-1">%</span>
                </div>
            </div>
            <div>
                <p class="text-[9px] font-bold text-gray-500 uppercase">Activity</p>
                <div class="flex items-end gap-1">
                    <span class="text-xl font-extrabold">{patient['activity_level']}/5</span>
                </div>
            </div>
        </div>
        <div class="h-12 bg-gray-100 rounded overflow-hidden mb-4">
            <img class="w-full h-full object-cover opacity-60 grayscale brightness-110" src="{IMG_URLS[idx % 4]}"/>
        </div>
        <div class="flex justify-between border-t pt-4">
            <span class="text-[10px] font-bold text-gray-500 uppercase">Medication</span>
            <span class="px-2 py-0.5 rounded bg-green-100 text-green-800 text-[10px] font-bold">
                {'Adherent' if patient['medication_adherence'] > 0.7 else 'Delayed'}
            </span>
        </div>
    </div>
    '''

def format_resources(global_state: Dict) -> str:
    return f'''
    <div class="flex flex-wrap gap-4 items-center justify-between bg-blue-600 p-4 rounded-xl text-white">
        <div class="flex gap-6 flex-wrap">
            <div class="flex items-center gap-2">
                <span class="material-symbols-outlined">medical_services</span>
                <span>Doctors: {global_state.get('available_doctors',0)}/{global_state.get('total_doctors',0)}</span>
            </div>
            <div class="flex items-center gap-2">
                <span class="material-symbols-outlined">bed</span>
                <span>ICU Beds: {global_state.get('icu_beds',0)}/{global_state.get('total_icu_beds',0)}</span>
            </div>
            <div class="flex items-center gap-2">
                <span class="material-symbols-outlined">warning</span>
                <span>Emergency Level: {global_state.get('emergency_level',0)}</span>
            </div>
        </div>
    </div>
    '''

def format_explanation(action: Dict, reward: float, step: int, info: Dict) -> str:
    explanation = info.get("explanation", "Click 'AI Step' to view reasoning.")
    action_text = action.get('action', 'Waiting...')
    if action.get('patient_id') is not None and action_text != "Waiting...":
        action_text = f"{action_text} (Patient {action['patient_id']})"
    return f'''
    <div class="bg-white rounded-xl p-6 shadow-md h-full">
        <div class="flex justify-between items-start mb-4">
            <div class="flex items-center gap-3">
                <div class="w-10 h-10 rounded-full bg-blue-600 flex items-center justify-center">
                    <span class="material-symbols-outlined text-white">smart_toy</span>
                </div>
                <div>
                    <h3 class="font-bold text-gray-800">Agent Strategy</h3>
                    <p class="text-xs text-gray-500">Optimizing Resource Allocation</p>
                </div>
            </div>
            <div class="bg-blue-100 text-blue-800 px-3 py-1 rounded-full text-[10px] font-bold">
                Step {step:03d} / 100
            </div>
        </div>
        <div class="grid md:grid-cols-2 gap-6 mt-4">
            <div>
                <h4 class="text-[10px] font-bold text-gray-500 uppercase tracking-wider">Latest Action</h4>
                <div class="bg-gray-50 p-3 rounded-lg border-l-4 border-blue-600 mt-1">
                    <p class="text-sm font-semibold text-gray-800">{action_text}</p>
                </div>
                <h4 class="text-[10px] font-bold text-gray-500 uppercase tracking-wider mt-4">Reasoning</h4>
                <p class="text-sm text-gray-600 leading-relaxed mt-1">{explanation}</p>
            </div>
            <div class="bg-gray-50 rounded-xl p-4 text-center">
                <h4 class="text-[10px] font-bold text-gray-500 uppercase">Current Reward</h4>
                <span class="text-4xl font-extrabold text-green-600">+{reward:.3f}</span>
                <div class="mt-4 w-full bg-gray-200 h-1.5 rounded-full overflow-hidden">
                    <div class="bg-green-500 h-full" style="width: {reward*100:.0f}%"></div>
                </div>
                <p class="text-[10px] mt-2 text-green-600 font-semibold">Efficiency: {reward*100:.0f}%</p>
            </div>
        </div>
    </div>
    '''

def reset_simulation(num_patients: int, task_level: str):
    global env, episode_active, current_state
    env = HealthcareEnvironment(num_patients=num_patients, task_level=task_level)
    state = env.reset()
    current_state = state
    episode_active = True
    
    critical_count = sum(p.get("critical_flag", False) for p in state["patients"])
    stable_count = len(state["patients"]) - critical_count
    
    header = f'''
    <div class="flex justify-between items-end mb-4">
        <h3 class="font-bold text-2xl text-gray-800">Live Patient Monitor</h3>
        <div class="flex gap-2">
            <span class="flex items-center gap-1.5 px-3 py-1 rounded-full bg-red-100 text-red-800 text-[10px] font-bold">
                <span class="w-1.5 h-1.5 rounded-full bg-red-600 animate-pulse"></span>
                {critical_count} CRITICAL
            </span>
            <span class="flex items-center gap-1.5 px-3 py-1 rounded-full bg-green-100 text-green-800 text-[10px] font-bold">
                <span class="w-1.5 h-1.5 rounded-full bg-green-600"></span>
                {stable_count} STABLE
            </span>
        </div>
    </div>
    <div class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-6">
    '''
    
    patients_html = header + "".join(format_patient_card(p, idx) for idx, p in enumerate(state["patients"])) + "</div>"
    resources_html = format_resources(state["global"])
    explanation_html = format_explanation({"action": "None", "patient_id": None}, 0.0, 0, {"explanation": "Simulation ready. Click AI Step."})
    return patients_html, resources_html, explanation_html, "Reset complete."

def ai_step():
    global env, episode_active, current_state
    if env is None:
        return "Please reset first.", "No resources", "No explanation", "No environment."
    if not episode_active:
        return "Episode finished. Reset to continue.", "No resources", "No explanation", "Episode finished."
    
    state = env._get_state()
    action = agent.get_action(state)
    next_state, reward, done, info = env.step(action)
    current_state = next_state
    
    critical_count = sum(p.get("critical_flag", False) for p in next_state["patients"])
    stable_count = len(next_state["patients"]) - critical_count
    
    header = f'''
    <div class="flex justify-between items-end mb-4 mt-8">
        <h3 class="font-bold text-2xl text-gray-800">Live Patient Monitor</h3>
        <div class="flex gap-2">
            <span class="flex items-center gap-1.5 px-3 py-1 rounded-full bg-red-100 text-red-800 text-[10px] font-bold">
                <span class="w-1.5 h-1.5 rounded-full bg-red-600 animate-pulse"></span>
                {critical_count} CRITICAL
            </span>
            <span class="flex items-center gap-1.5 px-3 py-1 rounded-full bg-green-100 text-green-800 text-[10px] font-bold">
                <span class="w-1.5 h-1.5 rounded-full bg-green-600"></span>
                {stable_count} STABLE
            </span>
        </div>
    </div>
    <div class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-6">
    '''
    
    patients_html = header + "".join(format_patient_card(p, idx) for idx, p in enumerate(next_state["patients"])) + "</div>"
    resources_html = format_resources(next_state["global"])
    explanation_html = format_explanation(action, reward, env.current_step, info)
    status = f"Step {env.current_step} completed. Reward: {reward:.3f}"
    if done:
        episode_active = False
        status = f"Episode finished. Final reward: {reward:.3f}"
    return patients_html, resources_html, explanation_html, status

def run_batch_evaluation():
    easy_task = EasyTask()
    medium_task = MediumTask()
    hard_task = HardTask(num_patients=4)
    def agent_fn(state):
        return agent.get_action(state)
    
    easy_res = easy_task.evaluate(agent_fn)
    medium_res = medium_task.evaluate(agent_fn)
    hard_res = hard_task.evaluate(agent_fn)
    
    final_score = 0.2 * easy_res["score"] + 0.3 * medium_res["score"] + 0.5 * hard_res["score"]
    survival_pct = ((easy_res.get('survival_rate',0) + medium_res.get('survival_rate',0) + hard_res.get('survival_rate',0)) / 3.0) * 100
    hard_success = hard_res.get('score', 0) * 100
    
    # Determine bar height dynamically (max 100%)
    bar_height = min(100, max(20, final_score * 100))
    
    summary_html = f"""
    <div class="space-y-8 mt-6 max-w-6xl mx-auto w-full">
        <!-- Dashboard Stats Grid -->
        <div class="grid grid-cols-1 md:grid-cols-4 gap-6">
            <div class="bg-white p-6 rounded-xl shadow-md">
                <div class="text-gray-500 text-xs font-bold uppercase">Weighted Score Avg</div>
                <div class="text-3xl font-extrabold text-blue-600">{final_score*100:.1f}</div>
            </div>
            <div class="bg-white p-6 rounded-xl shadow-md">
                <div class="text-gray-500 text-xs font-bold uppercase">Total Survival Rate</div>
                <div class="text-3xl font-extrabold text-gray-800">{survival_pct:.1f}%</div>
            </div>
            <div class="bg-white p-6 rounded-xl shadow-md">
                <div class="text-gray-500 text-xs font-bold uppercase">Hard Task Success</div>
                <div class="text-3xl font-extrabold text-red-600">{hard_success:.1f}%</div>
            </div>
            <div class="bg-white p-6 rounded-xl shadow-md">
                <div class="text-gray-500 text-xs font-bold uppercase">Last Run Stability</div>
                <div class="text-3xl font-extrabold text-green-600">High</div>
                <div class="text-[10px] text-green-700 font-bold">VALIDATED</div>
            </div>
        </div>
        
        <!-- Scoring Table -->
        <div class="bg-white rounded-2xl shadow-md overflow-hidden">
            <div class="p-6 border-b flex justify-between items-center bg-gray-50">
                <h3 class="text-lg font-bold text-gray-800">Evaluation Scoring Matrix</h3>
                <span class="px-3 py-1 bg-gray-200 rounded-full text-[11px] font-bold">Formula: 0.2E + 0.3M + 0.5H</span>
            </div>
            <div class="overflow-x-auto">
                <table class="w-full text-left">
                    <thead class="bg-gray-100">
                        <tr>
                            <th class="px-6 py-4 text-[11px] font-bold text-gray-500 uppercase">Evaluation Group</th>
                            <th class="px-6 py-4 text-[11px] font-bold text-gray-500 uppercase">Survival Rate</th>
                            <th class="px-6 py-4 text-[11px] font-bold text-gray-500 uppercase text-center">Easy (0.2)</th>
                            <th class="px-6 py-4 text-[11px] font-bold text-gray-500 uppercase text-center">Medium (0.3)</th>
                            <th class="px-6 py-4 text-[11px] font-bold text-gray-500 uppercase text-center">Hard (0.5)</th>
                            <th class="px-6 py-4 text-[11px] font-bold text-gray-500 uppercase text-right">Weighted Score</th>
                        </tr>
                    </thead>
                    <tbody class="divide-y">
                        <tr class="hover:bg-blue-50">
                            <td class="px-6 py-5 font-bold text-gray-800">Latest Assessment</td>
                            <td class="px-6 py-5">
                                <div class="flex items-center gap-3">
                                    <div class="w-16 bg-gray-200 h-1.5 rounded-full overflow-hidden">
                                        <div class="bg-green-500 h-full" style="width: {survival_pct}%"></div>
                                    </div>
                                    <span class="text-sm font-bold text-green-600">{survival_pct:.0f}%</span>
                                </div>
                            </td>
                            <td class="px-6 py-5 text-center">{easy_res['score']*100:.1f}</td>
                            <td class="px-6 py-5 text-center">{medium_res['score']*100:.1f}</td>
                            <td class="px-6 py-5 text-center">{hard_res['score']*100:.1f}</td>
                            <td class="px-6 py-5 text-right font-extrabold text-blue-600">{final_score*100:.1f}</td>
                        </tr>
                    </tbody>
                </table>
            </div>
        </div>
        
        <!-- Trend Chart & Suggestion -->
        <div class="grid grid-cols-1 lg:grid-cols-3 gap-8">
            <div class="lg:col-span-2 bg-white p-8 rounded-2xl shadow-md">
                <h4 class="text-xl font-extrabold text-gray-800 mb-6">Performance Stability Trend</h4>
                <div class="h-48 flex items-end gap-3 justify-between px-4 relative">
                    <div class="w-full bg-blue-100 rounded-t-lg h-[60%]"><div class="bg-blue-600 h-[80%] rounded-t-lg"></div><div class="text-center text-[10px] font-bold mt-2">MAR</div></div>
                    <div class="w-full bg-blue-100 rounded-t-lg h-[70%]"><div class="bg-blue-600 h-[85%] rounded-t-lg"></div><div class="text-center text-[10px] font-bold mt-2">APR</div></div>
                    <div class="w-full bg-blue-100 rounded-t-lg h-[65%]"><div class="bg-blue-600 h-[90%] rounded-t-lg"></div><div class="text-center text-[10px] font-bold mt-2">MAY</div></div>
                    <div class="w-full bg-blue-100 rounded-t-lg h-[80%]"><div class="bg-blue-600 h-[75%] rounded-t-lg"></div><div class="text-center text-[10px] font-bold mt-2">JUN</div></div>
                    <div class="w-full bg-blue-100 rounded-t-lg" style="height: {bar_height}%"><div class="bg-blue-600 rounded-t-lg" style="height: {bar_height}%"></div><div class="text-center text-[10px] font-bold mt-2">NOW</div></div>
                </div>
            </div>
            <div class="bg-gradient-to-br from-blue-700 to-blue-900 rounded-2xl p-8 text-white">
                <span class="bg-white/20 text-[10px] font-bold uppercase px-2 py-1 rounded">System Suggestion</span>
                <h4 class="text-xl font-bold mt-2">{'Agent performing optimally' if final_score > 0.8 else 'Optimization recommended'}</h4>
                <p class="text-blue-100 text-sm mt-4">Consider retraining the model with more diverse scenarios to improve hard task performance.</p>
                <button class="bg-white text-blue-900 font-bold py-3 rounded-xl text-sm mt-8 w-full hover:bg-blue-50 transition">View Optimization Plan</button>
            </div>
        </div>
    </div>
    """
    return summary_html

# Custom CSS — Gradio 6 compatible (no head= param)
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=Inter:wght@400;500;600&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200&display=swap');

body, .gradio-container {
    background-color: #f8f9ff !important;
    color: #1e293b !important;
    font-family: 'Inter', sans-serif !important;
}
h1, h2, h3, h4 {
    font-family: 'Manrope', sans-serif !important;
}
.material-symbols-outlined {
    font-family: 'Material Symbols Outlined';
    font-weight: normal;
    font-style: normal;
    font-size: 24px;
    line-height: 1;
    letter-spacing: normal;
    text-transform: none;
    display: inline-block;
    white-space: nowrap;
    word-wrap: normal;
    direction: ltr;
    font-variation-settings: 'FILL' 0, 'wght' 400, 'GRAD' 0, 'opsz' 24;
}
"""

with gr.Blocks(title="Clinical Command | Healthcare Monitor", css=custom_css) as demo:
    # Inject Tailwind CSS (Gradio 6-compatible approach via gr.HTML)
    gr.HTML("""
    <script src="https://cdn.tailwindcss.com"></script>
    <script>
    tailwind.config = {
        theme: {
            extend: {
                fontFamily: {
                    headline: ['Manrope', 'sans-serif'],
                    body: ['Inter', 'sans-serif'],
                }
            }
        }
    };
    </script>
    <style>
    /* Override Gradio default styles for better HTML rendering */
    .prose { max-width: none !important; }
    </style>

    <!-- App Header -->
    <div style="background: linear-gradient(to right, #1d4ed8, #2563eb); padding: 16px 24px; border-radius: 0 0 16px 16px; box-shadow: 0 4px 12px rgba(0,0,0,0.15); margin-bottom: 16px;">
        <div class="flex justify-between items-center flex-wrap gap-4">
            <h2 style="color: white; font-family: Manrope, sans-serif; font-weight: 800; font-size: 1.25rem; margin: 0;">🏥 Clinical Command</h2>
            <div class="flex gap-3 items-center">
                <button style="background: #dc2626; color: white; padding: 6px 16px; border-radius: 8px; font-size: 12px; font-weight: 700; border: none; cursor: pointer; font-family: Inter, sans-serif;">⚠ Emergency Alert</button>
                <span class="material-symbols-outlined" style="color: rgba(255,255,255,0.8); cursor: pointer;">notifications</span>
                <span class="material-symbols-outlined" style="color: rgba(255,255,255,0.8); cursor: pointer;">settings</span>
                <div style="width: 32px; height: 32px; border-radius: 50%; overflow: hidden; border: 2px solid rgba(255,255,255,0.3);"><img style="width:100%; height:100%; object-fit:cover;" src="https://lh3.googleusercontent.com/aida-public/AB6AXuDyXPJ-MLcIA1MtxNgdYYpX4wu-xlQOaDje3oQ6-MB8Qeg5RVNsErrwiN0h99OViPWaUYDLe0BD_Exmm7rioQ8xl9uRexRzl68-EcetsNe5jA_kU5OfisvmYoHCzacwmM3k-JqTB2yMTMUQ7Ro1FcbbFLHtRAs8rIf1o8Pkxfb1AD2ug9T_-DYZ2VKdZKNbiVEBd0Q33-VsuPt8fXUS6t1w2mfHyPF5xFnxgknv6-oMcwcJ4ZvbucgXvPn-nXDUaP5ELH3yovrJHFA"/></div>
            </div>
        </div>
    </div>
    """)
    
    with gr.Tabs():
        with gr.TabItem("🧪 Live Simulation"):
            with gr.Row():
                with gr.Column(scale=4):
                    gr.HTML('<div class="bg-white rounded-xl p-6 shadow-md"><div class="flex items-center gap-2 mb-4"><span class="material-symbols-outlined text-blue-600">tune</span><h3 class="font-bold text-gray-800">Simulation Controls</h3></div>')
                    num_patients = gr.Slider(1, 5, value=4, step=1, label="Number of Patients")
                    task_level = gr.Dropdown(["easy", "medium", "hard"], value="hard", label="Task Difficulty")
                    reset_btn = gr.Button("🔄 Reset Environment", variant="primary")
                    step_btn = gr.Button("▶ AI Step", variant="primary")
                    status_msg = gr.Textbox(label="System Status", interactive=False)
                    gr.HTML('</div>')
                with gr.Column(scale=8):
                    explanation_html = gr.HTML(value='<div class="bg-white rounded-xl p-6 shadow-md text-center text-gray-500">Agent explanation will appear here.</div>')
            
            resources_html = gr.HTML(value="<div class='bg-blue-600 p-4 rounded-xl text-white text-center'>Resources will appear after reset.</div>")
            patients_html = gr.HTML(value='<div class="bg-white rounded-xl p-8 text-center text-gray-500">Patient cards will appear after reset.</div>')
            
            reset_btn.click(reset_simulation, inputs=[num_patients, task_level], outputs=[patients_html, resources_html, explanation_html, status_msg])
            step_btn.click(ai_step, inputs=[], outputs=[patients_html, resources_html, explanation_html, status_msg])
        
        with gr.TabItem("📊 Batch Evaluation"):
            gr.HTML('''
            <div class="max-w-6xl mx-auto w-full mt-4">
                <h2 class="text-3xl font-extrabold text-gray-800">Batch Evaluation</h2>
                <p class="text-gray-500 mt-1">Aggregate performance across standardized simulations.</p>
            </div>
            ''')
            eval_btn = gr.Button("▶ Run Full Evaluation", variant="primary")
            eval_summary = gr.HTML(value='<div class="bg-white rounded-xl p-8 text-center text-gray-500 mt-6 shadow-md">Click "Run Full Evaluation" to see results.</div>')
            eval_btn.click(run_batch_evaluation, outputs=[eval_summary])

if __name__ == "__main__":
    demo.launch(share=False)