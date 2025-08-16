import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim

def train_model(model, dataset, epochs=10, batch_size=4, lr=0.01):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0
        for user, item, cuisine, rating in loader:
            optimizer.zero_grad()
            pred = model(user, item, cuisine)
            loss = criterion(pred, rating)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss/len(loader):.4f}")

    return model
