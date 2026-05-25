import torch
import torch.nn as nn

class EnergyBasedOOD:
    def __init__(self, threshold: float = -10.0):
        self.threshold = threshold

    def score(self, logits: torch.Tensor):
        # Energy = -T * logSumExp(logits / T)
        energy = -torch.logsumexp(logits, dim=1)
        is_ood = energy.item() > self.threshold
        return {
            "energy_score": energy.item(),
            "is_ood": is_ood
        }
