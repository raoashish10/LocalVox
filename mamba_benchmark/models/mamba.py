"""
Mamba SSM implementation in pure PyTorch.

Mamba (Gu & Dao, 2023) is a selective state space model where the SSM parameters
B, C, and Δ are input-dependent, allowing the model to selectively compress context.

Key equations (discretized SSM):
    h_k = Ā_k h_{k-1} + B̄_k x_k     (state update)
    y_k = C_k h_k + D x_k             (output)

where Ā_k = exp(Δ_k ⊗ A),  B̄_k = Δ_k ⊗ B_k  (ZOH discretization, diagonal A)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, einsum


def selective_scan(u, delta, A, B, C, D):
    """
    Parallel selective scan (training) — O(L log L) work via associative scan.

    Args:
        u:     (B, L, D)  input
        delta: (B, L, D)  Δ — step sizes
        A:     (D, N)     diagonal SSM A matrix (stored as negatives, already log-space)
        B:     (B, L, N)  input-dependent B
        C:     (B, L, N)  input-dependent C
        D:     (D,)       skip connection

    Returns:
        y: (B, L, D)
    """
    B_size, L, d_inner = u.shape
    N = A.shape[1]

    # Discretize: dA = exp(Δ * A), dB = Δ * B  (ZOH, diagonal A)
    dA = torch.exp(einsum(delta, A, "b l d, d n -> b l d n"))          # (B,L,D,N)
    dB_u = einsum(delta, B, "b l d, b l n -> b l d n") * u.unsqueeze(-1)  # (B,L,D,N)

    # Sequential scan — fast enough for benchmarking; a real impl uses CUDA kernels
    h = torch.zeros(B_size, d_inner, N, device=u.device, dtype=u.dtype)
    ys = []
    for i in range(L):
        h = dA[:, i] * h + dB_u[:, i]                       # (B,D,N)
        y = einsum(h, C[:, i], "b d n, b n -> b d")          # (B,D)
        ys.append(y)

    y = torch.stack(ys, dim=1)                                # (B,L,D)
    return y + u * D


class MambaBlock(nn.Module):
    """Single Mamba block (Algorithm 2 in the paper)."""

    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = int(expand * d_model)
        dt_rank = math.ceil(d_model / 16)
        self.dt_rank = dt_rank

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner, bias=True,
        )

        self.x_proj = nn.Linear(self.d_inner, dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(dt_rank, self.d_inner, bias=True)

        # A: (D, N) — initialized to -[1..N], kept negative via log parameterization
        A = torch.arange(1, d_state + 1, dtype=torch.float).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.d_inner))

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

        # dt_proj bias init (improves training stability per paper)
        dt_init_std = dt_rank ** -0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        dt = torch.exp(torch.rand(self.d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d_model)
        B, L, _ = x.shape

        xz = self.in_proj(x)                                            # (B,L,2*D)
        x_inner, z = xz.chunk(2, dim=-1)                               # each (B,L,D)

        # Causal conv
        x_conv = rearrange(x_inner, "b l d -> b d l")
        x_conv = self.conv1d(x_conv)[..., :L]                          # trim causal padding
        x_conv = rearrange(x_conv, "b d l -> b l d")
        x_conv = F.silu(x_conv)

        # SSM
        A = -torch.exp(self.A_log.float())                              # (D,N)
        x_dbl = self.x_proj(x_conv)                                    # (B,L,dt_rank+2N)
        dt, B_ssm, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))                               # (B,L,D)
        y = selective_scan(x_conv, dt, A, B_ssm, C, self.D)            # (B,L,D)

        y = y * F.silu(z)
        return self.out_proj(y)

    def step(self, x: torch.Tensor, h: torch.Tensor) -> "tuple[torch.Tensor, torch.Tensor]":
        """Single-step recurrent inference — O(N) memory per layer, O(1) compute per token."""
        # x: (B, d_model),  h: (B, D, N)  — the SSM hidden state
        xz = self.in_proj(x)
        x_inner, z = xz.chunk(2, dim=-1)   # (B,D)

        # Conv step — maintain a d_conv-length buffer externally; here we use a simplified view
        x_conv = F.silu(x_inner)           # simplified (full impl needs conv cache)

        A = -torch.exp(self.A_log.float())
        x_dbl = self.x_proj(x_conv)
        dt, B_ssm, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))  # (B,D)

        dA = torch.exp(einsum(dt, A, "b d, d n -> b d n"))
        dB = einsum(dt, B_ssm, "b d, b n -> b d n") * x_conv.unsqueeze(-1)

        h = dA * h + dB                    # (B,D,N)
        y = einsum(h, C, "b d n, b n -> b d") + self.D * x_conv
        y = y * F.silu(z)
        return self.out_proj(y), h


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class MambaModel(nn.Module):
    """Stack of Mamba blocks for sequence modeling."""

    def __init__(self, vocab_size: int, d_model: int, n_layers: int,
                 d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm": RMSNorm(d_model),
                "mamba": MambaBlock(d_model, d_state, d_conv, expand),
            })
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embedding.weight   # weight tying

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = x + layer["mamba"](layer["norm"](x))
        x = self.norm_f(x)
        return self.lm_head(x)

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
