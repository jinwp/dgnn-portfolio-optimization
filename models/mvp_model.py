import numpy as np
import torch

class MVPModel:
    def __init__(self, hist_window, mask_list, return_list, device='cpu'):
        self.hist_window = hist_window
        self.mask_list   = mask_list
        self.return_list = return_list
        self.device      = device

    def predict(self, t):
        mask = self.mask_list[t].squeeze(-1).bool()          

        R_hist_full = torch.stack(
            [self.return_list[i].float() for i in range(t-self.hist_window, t)],
            dim=0
        )                                                   
      
        R = R_hist_full[:, mask].cpu().numpy()
        
        cov = np.cov(R, rowvar=False)
        inv_cov = np.linalg.pinv(cov)

        ones = np.ones(inv_cov.shape[0])
        w = inv_cov.dot(ones)
        w /= ones.dot(inv_cov).dot(ones)

        w_tensor = torch.zeros(R_hist_full.shape[1], device=self.device)
        w_tensor[mask] = torch.from_numpy(w).float().to(self.device)

        return w_tensor
