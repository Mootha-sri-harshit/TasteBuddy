import torch
import torch.nn as nn


class HybridRecommender(nn.Module):
    def __init__(self, n_users, n_items, n_cuisines, emb_size=16):
        super().__init__()
        self.user_emb = nn.Embedding(n_users, emb_size)
        self.item_emb = nn.Embedding(n_items, emb_size)
        self.cuisine_emb = nn.Embedding(n_cuisines, emb_size)

        self.fc = nn.Sequential(
            nn.Linear(emb_size * 3, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, user, item, cuisine):
        u = self.user_emb(user)
        i = self.item_emb(item)
        c = self.cuisine_emb(cuisine)
        x = nn.functional.relu(torch.cat([u, i, c], dim=1))
        return self.fc(x).squeeze()
