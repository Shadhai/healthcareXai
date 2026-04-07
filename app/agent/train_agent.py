import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
from tqdm import tqdm

def quick_train(samples=5000):
    """Train RandomForest on variable number of patients (1,2,4) with padding."""
    np.random.seed(42)
    X, y = [], []
    
    for _ in tqdm(range(samples), desc="Generating training data"):
        num_patients = np.random.choice([1, 2, 4])
        features = []
        critical_exists = False
        low_adherence = False
        
        for _ in range(num_patients):
            hr = np.random.randint(60, 140)
            bp_sys = np.random.randint(90, 180)
            bp_dia = np.random.randint(60, 110)
            o2 = np.random.randint(85, 100)
            activity = np.random.randint(1, 6)
            adherence = np.random.uniform(0.3, 1.0)
            critical = np.random.choice([0, 1], p=[0.75, 0.25])  # 15% critical
            features.extend([hr, bp_sys, bp_dia, o2, activity, adherence, critical])
            if critical:
                critical_exists = True
            if adherence < 0.5:
                low_adherence = True
        
        # Pad to 4 patients with neutral values
        for _ in range(4 - num_patients):
            # Neutral patient (healthy, non-critical)
            features.extend([78, 118, 78, 98, 2, 0.9, 0])
        
        # Global resources
        features.append(np.random.randint(0, 4))  # available_doctors
        features.append(np.random.randint(0, 4))  # icu_beds
        X.append(features)
        
        # Label
        if critical_exists:
            y.append(4)  # allocate_doctor
        elif low_adherence:
            y.append(1)  # send_reminder
        else:
            y.append(0)  # do_nothing
    
    X = np.array(X)
    y = np.array(y)
    model = RandomForestClassifier(n_estimators=120, max_depth=12, random_state=42)
    model.fit(X, y)
    os.makedirs("models_saved", exist_ok=True)
    joblib.dump(model, "models_saved/rf_model.pkl")
    print(f"Model saved to models_saved/rf_model.pkl (trained on {samples} samples with variable patient counts)")

if __name__ == "__main__":
    quick_train()