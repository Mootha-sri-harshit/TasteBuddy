# src/recommend.py
import torch
import numpy as np
from .model import HybridRecommender

def recommend_top_k(model: torch.nn.Module, dataset, user_raw_id, k=5, device="cpu"):
    """
    Returns a list of dicts:
    [
      {"restaurant_id": <raw id>, "cuisine": ..., "price": ..., "avg_rating": ..., "score": ...},
      ...
    ]
    """
    if user_raw_id not in dataset.user2idx:
        raise ValueError(f"User {user_raw_id} not found in dataset.")

    model.to(device).eval()
    uidx = dataset.user2idx[user_raw_id]

    # All item indices
    item_idx_list = sorted(list(dataset.item_meta.keys()))  # these are item_idx values
    iidx = torch.tensor(item_idx_list, dtype=torch.long, device=device)

    # cuisine idx per item
    # find cuisine_idx for each item (use dataset.data)
    # safe mapping: grouping in dataset already done; but we can map via data
    cidx_map = dataset.data.groupby('item_idx')['cuisine_idx'].first().to_dict()
    cidx = torch.tensor([cidx_map.get(ii, 0) for ii in item_idx_list], dtype=torch.long, device=device)

    # price: optional
    if dataset.has_price:
        price_map = dataset.data.groupby('item_idx')['price'].first().to_dict()
        price = torch.tensor([float(price_map.get(ii, 0.0)) for ii in item_idx_list], dtype=torch.float32, device=device)
        # normalize price for model input if your model expects normalized; assume model used raw price not used in this simpler version.
        # If model expects normalized price, you should adapt to use the same normalization used during training.
    else:
        # use zeros placeholder; model in simplified version may not take price
        price = None

    # prepare user tensor
    u_tensor = torch.full((len(item_idx_list),), uidx, dtype=torch.long, device=device)

    # forward depends on model signature: our earlier mid-version model signature was (uidx, iidx, cidx, price_norm)
    # but your simplified model may accept (user,item,cuisine) only. Try both cases.
    with torch.no_grad():
        try:
            if price is not None:
                scores = model(u_tensor, iidx, cidx, price).detach().cpu().numpy()
            else:
                # model might accept (user,item,cuisine) only
                scores = model(u_tensor, iidx, cidx).detach().cpu().numpy()
        except TypeError:
            # fallback: try (user,item,cuisine) call
            scores = model(u_tensor, iidx, cidx).detach().cpu().numpy()

    # pick top-k
    topk_idx = np.argsort(scores)[::-1][:k]
    results = []
    for idx in topk_idx:
        ii = item_idx_list[idx]
        meta = dataset.item_meta.get(ii, {})
        results.append({
            "restaurant_id": int(meta.get("restaurant_id")),
            "cuisine": meta.get("cuisine"),
            "price": None if meta.get("price") is None else float(meta.get("price")),
            "avg_rating": float(meta.get("avg_rating", 0.0)),
            "score": float(scores[idx])
        })
    return results
