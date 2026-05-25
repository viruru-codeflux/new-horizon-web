import torch
import torch.nn as nn
import numpy as np

class MonteCarloDropout:
    def __init__(self, model: nn.Module, n_passes: int = 10):
        self.model = model
        self.n_passes = n_passes

    def predict(self, x: torch.Tensor):
        self.model.train() # Enable dropout during inference
        preds = [torch.softmax(self.model(x), dim=1) for _ in range(self.n_passes)]
        preds = torch.stack(preds)
        
        mean_prob = preds.mean(0)
        # Total Variance = Aleatoric + Epistemic
        epistemic = preds.var(0).mean(1) 
        
        return {
            "mean_probs": mean_prob,
            "uncertainty_score": epistemic.cpu().item()
        }
