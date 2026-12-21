from torch import nn


class ContextResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1536, width), nn.GELU(), nn.Dropout(0.2), nn.Linear(width, 1)
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, features, offset):
        return offset + self.layers(features)[:, 0]
