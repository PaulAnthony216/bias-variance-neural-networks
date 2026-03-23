import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=128, output_dim=10):
        super().__init__()

        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        return self.model(x)

if __name__ == "__main__":
    model = MLP(hidden_dim=128)
    x = torch.randn(128, 784)
    #print(x)
    out = model(x)
    print(out)
    print("Output shape:", out.shape)
