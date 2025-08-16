# src/dataset.py
import pandas as pd
import torch
from torch.utils.data import Dataset

class RatingsDataset(Dataset):
    def __init__(self, csv_path):
        self.data = pd.read_csv(csv_path)

        # Required columns: user_id, restaurant_id, rating, cuisine
        required = {"user_id","restaurant_id","rating","cuisine"}
        missing = required - set(self.data.columns)
        if missing:
            raise ValueError(f"Input CSV is missing columns: {missing}")

        # Map user and item IDs to indices
        self.user2idx = {u: i for i, u in enumerate(self.data['user_id'].unique())}
        self.item2idx = {m: i for i, m in enumerate(self.data['restaurant_id'].unique())}
        self.cuisine2idx = {c: i for i, c in enumerate(self.data['cuisine'].unique())}

        self.data['user_idx'] = self.data['user_id'].map(self.user2idx)
        self.data['item_idx'] = self.data['restaurant_id'].map(self.item2idx)
        self.data['cuisine_idx'] = self.data['cuisine'].map(self.cuisine2idx)

        # optional price column (may not exist)
        if 'price' in self.data.columns:
            self.has_price = True
            self.data['price'] = pd.to_numeric(self.data['price'], errors='coerce').fillna(0.0)
        else:
            self.has_price = False

        # build item metadata (restaurant_id -> {cuisine, price (if present), avg_rating})
        grp = self.data.groupby('item_idx')
        avg_rating = grp['rating'].mean().to_dict()
        cuisine_map = grp['cuisine'].first().to_dict()
        price_map = grp['price'].first().to_dict() if self.has_price else {}

        self.item_meta = {}
        for iidx, ridx in enumerate(self.item2idx):
            # note: enumerate over keys of item2idx yields raw restaurant_id order; map to iidx via lookup
            pass
        # easier: iterate stored item_idx values
        for iidx in sorted(self.data['item_idx'].unique()):
            raw_id = int(self.data.loc[self.data['item_idx']==iidx, 'restaurant_id'].iloc[0])
            self.item_meta[iidx] = {
                "restaurant_id": raw_id,
                "cuisine": cuisine_map.get(iidx, None),
                "avg_rating": float(avg_rating.get(iidx, 0.0)),
                "price": float(price_map.get(iidx, 0.0)) if self.has_price else None
            }

        self.n_users = len(self.user2idx)
        self.n_items = len(self.item2idx)
        self.n_cuisines = len(self.cuisine2idx)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        # return user_idx, item_idx, cuisine_idx, rating (price not needed for training unless you want)
        return (
            torch.tensor(row['user_idx'], dtype=torch.long),
            torch.tensor(row['item_idx'], dtype=torch.long),
            torch.tensor(row['cuisine_idx'], dtype=torch.long),
            torch.tensor(row['rating'], dtype=torch.float)
        )
