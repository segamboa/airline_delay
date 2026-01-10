""" Task to generate a model from the data. """

import pandas as pd

from challenge.model import DelayModel, save_model

if __name__ == "__main__":
    import os

    DATA_PATH = "data/data.csv"
    MODEL_DIR = "models"
    MODEL_PATH = os.path.join(MODEL_DIR, "trained_model.pkl")

    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load data
    data = pd.read_csv(DATA_PATH)

    # Train model
    model = DelayModel()
    X, y = model.preprocess(data=data, target_column="delay")
    model.fit(features=X, target=y)

    # Save model
    save_model(model, MODEL_PATH)

    print(f"Model saved to {MODEL_PATH}")

