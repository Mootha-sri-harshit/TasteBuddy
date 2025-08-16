import torch
from torch.utils.data import DataLoader
import torch.nn as nn

def evaluate_model(model, dataset):
    loader = DataLoader(dataset, batch_size=4)
    criterion = nn.MSELoss()
    total_loss = 0
    with torch.no_grad():
        for user, item, cuisine, rating in loader:
            pred = model(user, item, cuisine)
            loss = criterion(pred, rating)
            total_loss += loss.item()
    print(f"Test MSE: {total_loss/len(loader):.4f}")
