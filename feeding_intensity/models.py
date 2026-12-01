import torch
from torch import nn
import torch.nn.functional as F

class TemporalBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=padding, dilation=dilation),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if out.shape[-1] != x.shape[-1]:
            out = out[..., : x.shape[-1]]
        return x + out

class PRPTCNRegressor(nn.Module):

    def __init__(
        self,
        r_count: int = 3,
        k_count: int = 12,
        c_count: int = 29,
        hidden_dim: int = 128,
        tcn_layers: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        input_dim = r_count * k_count * c_count
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.tcn = nn.Sequential(
            *[TemporalBlock(hidden_dim, dilation=2**i, dropout=dropout) for i in range(tcn_layers)]
        )
        self.head = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim // 2, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, t_count, r_count, k_count, c_count = x.shape
        x = x.reshape(bsz, t_count, r_count * k_count * c_count)
        x = self.input_proj(x)
        x = x.transpose(1, 2)
        x = self.tcn(x)
        pred = self.head(x).squeeze(1)
        return F.softplus(pred)
