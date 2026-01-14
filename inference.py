import joblib
import pandas as pd
import numpy as np
import os

# --- Configuration ---
MODEL_DIR = 'saved_models'
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.joblib')

def load_artifacts():
    """Loads the scaler and all models from the saved_models directory."""
    if not os.path.exists(SCALER_PATH):
        raise FileNotFoundError(f"Scaler not found at {SCALER_PATH}. Did you run the saving script?")
    
    # 1. Load the Scaler
    scaler = joblib.load(SCALER_PATH)
    print(f"✅ Loaded Scaler from {SCALER_PATH}")
    
    # 2. Load all Models
    models = {}
    for filename in os.listdir(MODEL_DIR):
        if filename.endswith('.joblib') and filename != 'scaler.joblib':
            model_name = filename.replace('.joblib', '').replace('_', ' ')
            model_path = os.path.join(MODEL_DIR, filename)
            models[model_name] = joblib.load(model_path)
            print(f"✅ Loaded Model: {model_name}")
            
    return scaler, models

def get_new_data():
    """
    Generates dummy data for demonstration.
    Replace this with code to load your actual 'parkinsons_data.csv' or API data.
    """
    # Your training data had 22 features (based on X_train_scaled.shape in your notebook)
    # We generate a random sample with 22 features for testing
    num_features = 22
    dummy_data = np.random.rand(1, num_features)
    
    # Create a DataFrame (optional, but good practice if your pipeline expects column names)
    # If you know your column names, put them here instead of the range
    columns = [f'feature_{i}' for i in range(num_features)]
    df = pd.DataFrame(dummy_data, columns=columns)
    
    print(f"\n📝 Generated dummy data with shape: {df.shape}")
    return df

def make_predictions(scaler, models, new_data):
    """
    Scales the data and makes predictions using all loaded models.
    """
    print("-" * 40)
    print("🚀 Starting Predictions...")
    print("-" * 40)
    
    # 1. Scale the new data using the loaded scaler
    # CRITICAL: The model expects data in the same range as the training data
    try:
        new_data_scaled = scaler.transform(new_data)
    except ValueError as e:
        print(f"❌ Error during scaling: {e}")
        print("Ensure your new data has the exact same number of columns (22) as the training data.")
        return

    # 2. Predict with each model
    for name, model in models.items():
        try:
            prediction = model.predict(new_data_scaled)[0]
            
            # Get probability if the model supports it (e.g., for ROC-AUC or confidence)
            probability = "N/A"
            if hasattr(model, "predict_proba"):
                # Probability of class 1 (Positive)
                probability = f"{model.predict_proba(new_data_scaled)[0][1]:.4f}"
            
            # Interpret result (0 = Healthy, 1 = Parkinson's)
            result_text = "Parkinson's Detected" if prediction == 1 else "Healthy"
            
            print(f"🔹 {name:<25} | Prediction: {prediction} ({result_text}) | Probability (Class 1): {probability}")
            
        except Exception as e:
            print(f"❌ Error predicting with {name}: {e}")

if __name__ == "__main__":
    # A. Load tools
    try:
        loaded_scaler, loaded_models = load_artifacts()
        
        # B. Get data (Replace this function call with your actual data loading)
        input_data = get_new_data()
        
        # C. Run Inference
        make_predictions(loaded_scaler, loaded_models, input_data)
        
    except Exception as e:
        print(f"\n❌ Critical Error: {e}")