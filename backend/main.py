# backend/main.py
from fastapi import FastAPI
from pydantic import BaseModel
import torch
import pandas as pd
from src.dataset import RatingsDataset
from src.model import HybridRecommender
from src.recommend import recommend_top_k

app = FastAPI(title="Hybrid Recommender API")

# -----------------------------
# Load dataset and model
# -----------------------------
DATA_PATH = "data/restaurant_ratings.csv"
MODEL_PATH = "trained_model.pth"

# Dataset for recommendations
dataset = RatingsDataset(DATA_PATH)

# Load trained model
model = HybridRecommender(dataset.n_users, dataset.n_items, dataset.n_cuisines)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# Load raw CSV for user order history and validation
df = pd.read_csv(DATA_PATH)
user_ids_set = set(df["user_id"].unique())

# -----------------------------
# Request model
# -----------------------------
class Req(BaseModel):
    user_id: int
    k: int = 5

@app.post("/recommend")
def recommend(req: Req):
    if req.user_id not in user_ids_set:
        return {"error": f"User ID {req.user_id} not found in dataset."}
    try:
        recs = recommend_top_k(model, dataset, req.user_id, k=req.k, device="cpu")
        if not recs:
            return {"message": f"No recommendations available for user {req.user_id}"}
        return {"user_id": req.user_id, "recommendations": recs}
    except Exception as e:
        return {"error": str(e)}

# -----------------------------
# User order history endpoint
# -----------------------------
@app.get("/user/{user_id}/history")
def get_user_history(user_id: int):
    """Return all cuisines and ratings for a given user."""
    user_data = df[df["user_id"] == user_id][["restaurant_id", "cuisine", "rating"]]
    if user_data.empty:
        return {"message": f"No history found for user {user_id}"}
    return user_data.to_dict(orient="records")
