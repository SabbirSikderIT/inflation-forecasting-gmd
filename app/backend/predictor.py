import os
import json
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path

# --- Constants ---
BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "models"

FEATURES = ['infl', 'rGDP_pc', 'unemp', 'govdebt_GDP', 'CA_GDP', 'USDfx', 'REER', 'pop']
WINDOW = 10
HORIZON = 5

# --- Global Variables ---
models = {}
preprocessors = {}
available_models_list = []
load_errors = {}

class InputError(Exception):
    pass

# --- PyTorch VAE Architecture (FIXED to match Colab model) ---
class VAE_Encoder(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc_mu = nn.Linear(64, 16)
        self.fc_lv = nn.Linear(64, 16)      # FIXED: renamed from fc_logvar
        self.fc2 = nn.Linear(16, 64)        # FIXED: decoder layer added
        self.fc3 = nn.Linear(64, input_dim) # FIXED: decoder layer added
        self.relu = nn.ReLU()
        
    def forward(self, x):
        h = self.relu(self.fc1(x))
        return self.fc_mu(h), self.fc_lv(h)

# --- Load Models ---
def load_models():
    global available_models_list, load_errors
    
    try:
        preprocessors['imputer'] = joblib.load(MODEL_DIR / "imputer.pkl")
        preprocessors['scaler_X'] = joblib.load(MODEL_DIR / "scaler_X.pkl")
        preprocessors['scaler_y'] = joblib.load(MODEL_DIR / "scaler_y.pkl")
        
        with open(MODEL_DIR / "target_params.json", "r") as f:
            preprocessors['target_params'] = json.load(f)
            
        with open(MODEL_DIR / "ensemble_weights.json", "r") as f:
            preprocessors['ensemble_weights'] = json.load(f)

        models['AdaBoost'] = joblib.load(MODEL_DIR / "adaboost.pkl")
        models['Custom MLTE'] = joblib.load(MODEL_DIR / "custom_mlte.pkl")
        models['Custom VAE-Boost'] = joblib.load(MODEL_DIR / "custom_vae_boost.pkl")
        
        vae_enc = VAE_Encoder(WINDOW * len(FEATURES))
        vae_enc.load_state_dict(torch.load(MODEL_DIR / "vae_encoder.pth", map_location=torch.device('cpu')))
        vae_enc.eval()
        models['VAE_Encoder'] = vae_enc
        
        available_models_list = ['Ensemble', 'AdaBoost', 'Custom MLTE', 'Custom VAE-Boost']
        print("✅ Models loaded successfully.")
        
    except Exception as e:
        load_errors['general'] = str(e)
        print(f"❌ Error loading models: {e}")

def available_models():
    return available_models_list

MODEL_LABELS = {
    "Ensemble": "Proposed AOWE Ensemble",
    "AdaBoost": "AdaBoost",
    "Custom MLTE": "Custom MLTE",
    "Custom VAE-Boost": "Custom VAE-Boost"
}

# --- Preprocess Data ---
def prepare(df):
    missing_cols = [c for c in FEATURES if c not in df.columns]
    if missing_cols:
        raise InputError(f"Missing columns: {missing_cols}")
        
    df_window = df[FEATURES].tail(WINDOW)
    if len(df_window) < WINDOW:
        raise InputError(f"At least {WINDOW} years of data required.")
        
    X_raw = preprocessors['imputer'].transform(df_window.values)
    X_scaled = preprocessors['scaler_X'].transform(X_raw)
    
    X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=0.0, neginf=0.0)
        
    return {'df': df_window, 'X_scaled': X_scaled}

# --- Predict ---
def predict_all(window_data):
    X_scaled = window_data['X_scaled']
    X_flat = X_scaled.flatten().reshape(1, -1) 
    
    preds_scaled = {}
    
    try:
        # 1. Base Models
        preds_scaled['AdaBoost'] = models['AdaBoost'].predict(X_flat)[0]
        preds_scaled['Custom MLTE'] = models['Custom MLTE'].predict(X_flat)[0]
        
        # 2. VAE Extraction
        with torch.no_grad():
            mu, _ = models['VAE_Encoder'](torch.tensor(X_flat, dtype=torch.float32))
            mu_np = mu.numpy()
            
        mu_np = np.nan_to_num(mu_np, nan=0.0, posinf=0.0, neginf=0.0)
        X_hybrid = np.hstack((X_flat, mu_np))
        
        # 3. Custom VAE-Boost
        preds_scaled['Custom VAE-Boost'] = models['Custom VAE-Boost'].predict(X_hybrid)[0]
        
        # 4. Ensemble (UPDATED to read new nested JSON)
        ensemble_pred = 0
        ew = preprocessors['ensemble_weights']
        
        # Handle both old flat format and new nested format
        if 'aowe_top2' in ew:
            members = ew['aowe_top2']['members']
            weights = ew['aowe_top2']['weights']
        else:
            members = list(ew.keys())
            weights = list(ew.values())
            
        for name, weight in zip(members, weights):
            # Map new names to backend keys
            if name == 'VAE-Boost': name = 'Custom VAE-Boost'
            if name == 'AdaBoost': name = 'AdaBoost'
            if name == 'MLTE': name = 'Custom MLTE'
            
            if name in preds_scaled:
                ensemble_pred += weight * preds_scaled[name]
        
        # 5. Inverse Transform (UPDATED to read 'lo' and 'hi')
        def inverse(pred):
            log_p = preprocessors['scaler_y'].inverse_transform([[pred]])[0][0]
            shift = preprocessors['target_params'].get('shift', 1.0)
            lo = preprocessors['target_params'].get('lo', 0.0)
            hi = preprocessors['target_params'].get('hi', 100.0)
            real_p = np.exp(log_p) - shift
            return np.clip(real_p, lo, hi)
        
        final_preds = {k: round(float(inverse(v)), 2) for k, v in preds_scaled.items()}
        final_preds['Ensemble'] = round(float(inverse(ensemble_pred)), 2)
        
        return final_preds
        
    except Exception as e:
        print(f"Prediction Error: {str(e)}")
        raise InputError(f"Model prediction failed: {str(e)}")
