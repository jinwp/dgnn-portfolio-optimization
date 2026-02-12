import pandas as pd
import numpy as np
import torch
from collections import defaultdict
from typing import List, Tuple
import os
from tqdm import tqdm

def compute_returns(price_df: pd.DataFrame, window_size: int = 1) -> List[torch.Tensor]:
    return_list = []
    price_df['date'] = pd.to_datetime(price_df['date'])
    price_df = price_df.sort_values(by=['node_idx', 'date'])

    N = len(price_df['node_idx'].unique())

    unique_dates = sorted(price_df['date'].unique())

    for t in range(len(unique_dates)-window_size):
        current_date = unique_dates[t]
        future_date = unique_dates[t+window_size]

        current_prices = price_df[price_df['date'] == current_date].set_index('node_idx')['close']
        future_prices = price_df[price_df['date'] == future_date].set_index('node_idx')['close']

        # 공통된 node_idx만 계산
        common_nodes = current_prices.index.intersection(future_prices.index)

        returns = torch.zeros(N, dtype=torch.float32)
        for node_idx in range(N):
          if node_idx in common_nodes:
            future = future_prices[node_idx]
            curr = current_prices[node_idx]
            if curr != 0:  # 0으로 나누는 것 방지
                returns[node_idx] = (future-curr) / curr
            else:
              returns[node_idx] = 0
          else:
            returns[node_idx] = 0

        return_list.append(returns)

    return return_list

def build_graphs(price_df: pd.DataFrame,
                 feature_cols: List[str],
                 top_k: int,
                 window_size: int = 20,
                 cache_path: str = "data/graph_cache.pt",
                 return_window: int = 20
                 ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:

    # 저장된 파일이 있다면 불러오기
    if os.path.exists(cache_path):
        print(f"📦 Loading cached graphs from {cache_path}")
        return torch.load(cache_path, map_location='cpu', weights_only=False)

    print("🔨 Building graphs from scratch...")

    price_df[feature_cols] = price_df[feature_cols].astype(float)
    price_df['node_idx'], _ = pd.factorize(price_df['node_id'])
    
    # 날짜 정렬
    unique_dates = sorted(price_df['date'].unique())

    N = len(price_df['node_idx'].unique())
    F = len(feature_cols)

    X_list = []
    A_list = []
    mask_list = []
    date_list = []
    return_list = compute_returns(price_df, return_window)
    price_list = []
    node_list = price_df['node_id'].unique()
    daily_return_list = compute_returns(price_df, 1)

    for t in tqdm(range(window_size, len(unique_dates))):
        window_dates = unique_dates[t - window_size:t]
        window_dates = pd.to_datetime(window_dates)
        current_date = unique_dates[t]
        current_date = pd.to_datetime(current_date)

        # 윈도우 내 존재하는 종목 집합 계산
        available_nodes = set.intersection(*[
            set(price_df[price_df['date'] == d]['node_idx']) for d in window_dates
        ])
        if len(available_nodes) == 0:
            continue  # 이 window는 스킵

        # ────── 🔹 Node Features 생성 ──────
        X = torch.zeros((N, F), dtype=torch.float32)
        mask = torch.zeros((N, 1), dtype=torch.float32)
        price = torch.zeros((N, 1), dtype=torch.float32)

        today_df = price_df[(price_df['date'] == current_date)]
        for _, row in today_df.iterrows():
            node_idx = row['node_idx']
            try:
                feats = np.array([float(row[col]) for col in feature_cols], dtype=np.float32)
                X[node_idx] = torch.tensor(feats)
                mask[node_idx] = 1.0
                price[node_idx] = row['close']
            except Exception:
                continue  # feature 결측 등 예외 방지

        # ────── 🔹 Adjacency Matrix 생성 ──────
        window_df = price_df[price_df['date'].isin(window_dates)]
        pivot = window_df.pivot(index='date', columns='node_idx', values='close')
        common_node_idxs = [nid for nid in pivot.columns if nid in available_nodes]

        price_matrix = pivot[common_node_idxs].values.T  # [M x window]
        corr_matrix = np.corrcoef(price_matrix)
        np.fill_diagonal(corr_matrix, 0)

        # Top-k edge 생성
        A = np.zeros((N, N), dtype=np.float32)
        for i, idx_i in enumerate(common_node_idxs):
            topk = np.argsort(-corr_matrix[i])[:top_k]
            for j in topk:
                idx_j = common_node_idxs[j]
                A[idx_i, idx_j] = corr_matrix[i, j]

        A_tensor = torch.tensor(A, dtype=torch.float32)

        # 결과 저장
        X_list.append(X)
        A_list.append(A_tensor)
        mask_list.append(mask)
        date_list.append(current_date)
        price_list.append(price)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    torch.save((X_list, A_list, mask_list, date_list, return_list, price_list, node_list, daily_return_list), cache_path)
    print(f"✅ Graphs saved to {cache_path}")

    return X_list, A_list, mask_list, date_list, return_list, price_list, node_list, daily_return_list
