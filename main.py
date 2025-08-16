from src.dataset import RatingsDataset
from src.model import HybridRecommender
from src.train import train_model
import torch

dataset = RatingsDataset("data/restaurant_ratings.csv")
model = HybridRecommender(dataset.n_users, dataset.n_items, dataset.n_cuisines)

# Train
model = train_model(model, dataset, epochs=10, batch_size=4, lr=0.01)

# Save model
torch.save(model.state_dict(), "trained_model.pth")
print("✅ Model trained and saved as trained_model.pth")
