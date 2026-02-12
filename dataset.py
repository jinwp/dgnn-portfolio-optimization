from torch.utils.data import Dataset

class PortfolioDataset(Dataset):
    def __init__(self, A_list, X_list, mask_list, return_list, index_range, window=100):
        self.A_list = A_list
        self.X_list = X_list
        self.mask_list = mask_list
        self.return_list = return_list
        self.index_range = index_range
        self.window = window

    def __len__(self):
        return len(self.index_range)

    def __getitem__(self, idx):
        t = self.index_range[idx]
        A_seq = self.A_list[t - self.window:t]  # [window, N, N]
        X_seq = self.X_list[t - self.window:t]  # [window, N, F]
        mask_seq = self.mask_list[t - self.window:t]  # [window, N]
        ret = self.return_list[t]  # [N]

        return A_seq, X_seq, mask_seq, ret