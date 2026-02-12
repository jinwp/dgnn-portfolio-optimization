# Stock Portfolio Optimization using Dynamic GNN

A research project comparing performance of dynamic GNNs (EvolveGCN-H, EvolveGCN-O) and static GNN baselines (GCN, GAT, GraphSAGE) with traditional minimum-variance portfolio (from Markowitz Portfolio Theory) on KOSPI-200 data across different rebalancing periods (5, 20, 100).

## Introduction
Modern financial markets are dynamic systems in which numerous assets
interact and evolve in complex ways over time. Traditional portfolio
construction methods (such as Markowitz’s Modern Portfolio Theory) often
rely on short-term statistical approaches and fail to fully capture the
structural dynamics of the market.

In this study, we consider whether it is possible to model time-evolving
relationships between assets using a graph structure and construct a
portfolio that maximizes investment return based on this representation.

We test portfolio optimization performance between dynamic GNNs (EvolveGCN) and static GNNs (GCN, GAT, GraphSAGE), with baseline as result using Markowitz Minimum Variance Portfolio.

## Team
* 조승완
* 박진웅
* 박보성
* 김재은

## Experimental setup
### Dataset
* **price.csv**: historical market data with feature values, including node_id, OHLC (Open, High, Low, Close) prices, volume, PER, PBR, etc.
* **KOSPI200.csv**: closing price data per date on KOSPI200 (used for baseline performance metric calculation)
### Preprocessing
* **graph_builder.py**: generates time-series based graph snapshots (that would be fed into the GNN) through computing node features, top-k correlation adjacency matrices, masks, and returns. Top-k edges are formed based on pearson correlation coefficient from close price among items within window size.
* **predictor.py**: MLP layer with normalization and temperature-scaled softmax function (mapping node embeddings to portfolio weights)
* **utils.py**: helper functions, including sparse-tensor creation, argument parsing
### Model
* **mvp_model.py**: Markowitz minimum-variance portfolio model (for classical baseline metric)
#### Dynamic GNN [1]
* **egcn_h.py**: EvolveGCN-H which treats GCN weights as hidden states of GRU/LSTM architecture (**recommended when node features are more informative**).
* **egcn_o.py**: EvolveGCN-O which treats GCN weights as inputs and outputs for the GRU/LSTM architecture (**recommended when graph structure itself is more informative**).
#### Static GNN
* **static_model.py**: **GCN**, **GAT**, **GraphSAGE** models taken from Pytorch Geometric library

**portfolio-5/-20/-100.ipynb**: full pipeline code for training and printing out performance metrics for rebalancing windows of 5, 20, and 100 days, respectively.

## Training
**Objective: CVaR-loss minimization**

CVaR (Conditional Value-at-Risk) represents average loss among the worst losses at a certain confidence level α, and reflects extreme risks more accurately. By its mathematical nature, CVaR is a convex function, and thus effective on handling optimization task [2]. VaR (Value-at-Risk), on the other hand, may not be convex and thus can have multiple local minima (not effective for optimization task). Training with Sharpe-ratio as loss or BCE loss did not show effective performance, and thus we set our goal as CVaR-loss minimization.

We split the data set as 60% for training, 20% for validation, 20% for testing. Training was done for 400 epochs, with batch size of 64. With patience epoch set as 15, early stopping is triggered if validation loss does not improve for 15 epochs continuously.
Performance was measured by calculating mean return (%) maximum drawdown (%), and CVaR loss (%).

**Major hyperparameters**: 
* Window-size for edge correlation (used in graph_builder.py)
* Rebalancing period
* Window-size (how many previous graph snapshots to look at for predicting next one)

## Result
#### GNNs vs Minimum Variance Portfolio (MVP)
While MVP shows stronger performance than GNNs (both static and dynamic) on 5-day rebalancing period, GNNs starts outperforming them on 20-day rebalancing period, and strongly outperforms MVP for 100-day rebalancing period. This implies that static node features have meaningful impacts on portfolio optimization task.

#### Static GNN vs Dynamic GNN
While there are some exceptions, Dynamic GNNs mostly outperform static GNNs, showing the importance of temporal information on portfolio optimization task. The performance gap between static and dynamic GNNs increases along with the rebalancing period.

EGCNs (Dynamic GNN) usually show best performance when trained with window size of 50 days. Potential reason is that window size of 20 days does not provide enough information for GCN to be updated well, and is more vulnerable to data noises. On the other hand, 100-day window size can lead to overfitting, and thus more unstable training.
Especially for EGCN-H, which has more hidden states than EGCN-O, there will be higher chance of gradient vanishing/explosion with larger window size.

#### EGCN-H vs EGCN-O
In general, EGCN-O outperforms EGCN-H across different rebalancing periods and window sizes. For example, EGCN-O gave mean return of 37.4401%, while ECGN-H gave mean return of 34.5334% for rebalancing period of 100 days with window size of 20 days.

Possible reason for this is that in our experiment, we recompute adjacency matrix and graph for every t. For financial data, through events like shocks or interest rate fluctuations, sudden/volatile changes can happen to these graph edges (which would have more impacts than static node features like PER or PBR). Thus, for this continuous change in graph structure, EGCN-O would better fit for financial task.

## References
[1] EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs, Pareja, Aldo and Domeniconi, Giacomo and Chen, Jie and Ma, Tengfei and Suzumura, Toyotaro and Kanezashi, Hiroki and Kaler, Tim and Schardl, Tao B. and Leiserson, Charles E., Proceedings of the Thirty-Fourth AAAI Conference on Artificial Intelligence (AAAI-20), 2020.

[2] Analysis of criteria VaR and CVaR, Kibzun, Andrey I. and Kuznetsov, Evgeniy A., Journal of Banking & Finance, 2006.