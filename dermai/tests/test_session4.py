import torch
import torch.nn as nn
from src.uncertainty.mc_dropout import MonteCarloDropout
from src.uncertainty.ood_detection import EnergyBasedOOD

def test_uncertainty_ood():
    # 1. Create a dummy model
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(3, 16, 3),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(16 * 382 * 382, 10)
            )
            self.dropout = nn.Dropout(0.5)
        
        def forward(self, x):
            x = self.cnn(x)
            x = self.dropout(x)
            return x

    model = DummyModel()
    mc = MonteCarloDropout(model, n_passes=5)
    ood = EnergyBasedOOD(threshold=-5.0)

    # 2. Dummy input
    x = torch.randn(1, 3, 384, 384)

    # 3. Test MC Dropout
    results = mc.predict(x)
    print(f"MC Dropout Result: {results}")
    assert "uncertainty_score" in results
    assert results["mean_probs"].shape == (1, 10)

    # 4. Test OOD
    logits = model(x)
    ood_results = ood.score(logits)
    print(f"OOD Result: {ood_results}")
    assert "is_ood" in ood_results
    assert "energy_score" in ood_results

    print("✅ Uncertainty and OOD components verified!")

if __name__ == "__main__":
    test_uncertainty_ood()
