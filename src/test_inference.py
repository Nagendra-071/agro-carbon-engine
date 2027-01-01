import joblib
import numpy as np
import pandas as pd
from pathlib import Path

models_dir = Path("exported_models")
model_a = joblib.load(models_dir / "survival_model.pkl")
model_b = joblib.load(models_dir / "model_b_agroforestry.joblib")
feature_cols = joblib.load(models_dir / "model_b_features.joblib")
target_cols = joblib.load(models_dir / "model_b_targets.joblib")


# 2. Sample soil/weather + viable species (from the dataset ))
env_data = {
    'n': 60, 'p': 40, 'k': 45,
    'temperature': 26.5, 'humidity': 72.0, 'ph': 6.5,
    'rainfall': 1200.0
}


# 1. Model A: Predict top 4 viable species
a_in = pd.DataFrame([env_data])
if hasattr(model_a, "feature_names_in_"):
    a_in = a_in.rename(columns={c.lower(): c for c in model_a.feature_names_in_})
    a_in = a_in[list(model_a.feature_names_in_)]

probs = model_a.predict_proba(a_in)[0]
top_idx = np.argsort(probs)[::-1][:4]
viable_species = [str(model_a.classes_[i]).strip().lower() for i in top_idx]
print("Model A Top Species:", viable_species)


rows = []
for s in viable_species:
    row = env_data.copy()   # Copy soil parameters
    row['label'] = s        # Add the species label
    rows.append(row)

df_in = pd.DataFrame(rows)
df_encoded = pd.get_dummies(df_in, columns=['label'])
# Aligned columns strictly to what Model B was trained on
df_encoded = df_encoded.reindex(columns=feature_cols, fill_value=0)
preds = pd.DataFrame(model_b.predict(df_encoded), columns=target_cols)
results_df = pd.concat([pd.DataFrame({'label': viable_species}), preds], axis=1)

print("--- Model B Live Predictions ---")
print(results_df)

