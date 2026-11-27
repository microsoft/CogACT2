# Source: cogact/models/policy_head/diffusion/raype.py

"""RayPE — Ray Positional Encoding for the CogACT action head.

Additive Plücker Q/K bias on top of rotary. Follows arxiv 2606.27345 v2 (RayPE
paper, Algorithm 1) with Normalize-Gate-Inject (NGI):

  f_q = (d, m_hat, s)          f_k = (m_hat, d, s)          # 7-D
  pe_q = g ⊙ N_q(E_q f_q)      pe_k = g ⊙ N_k(E_k f_k)      # per token
  q ← q + α · pe_q             k ← k + α · pe_k             # broadcast heads

α is the only zero-init parameter: zeroing E_q/E_k too would kill α's gradient
and freeze the module at zero forever.

All parameters (E_q/E_k/G_s/N_q/N_k/α) are per-block; α is a per-layer scalar
(differs from paper where α is shared across blocks).
"""

from typing import Optional, Tuple

import torch
from torch import nn


class RayPELayer(nn.Module):
    """Per-block RayPE with per-layer scalar α (zero-init)."""

    def __init__(self, head_dim: int, gate_hidden: int):
        super().__init__()
        self.head_dim = head_dim
        self.E_q = nn.Linear(7, head_dim, bias=False)
        self.E_k = nn.Linear(7, head_dim, bias=False)
        self.G_s = nn.Sequential(
            nn.Linear(1, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, head_dim),
        )
        nn.init.kaiming_uniform_(self.G_s[0].weight, a=5 ** 0.5)
        nn.init.zeros_(self.G_s[0].bias)
        nn.init.zeros_(self.G_s[2].weight)
        nn.init.zeros_(self.G_s[2].bias)
        self.N_q = nn.RMSNorm(head_dim)
        self.N_k = nn.RMSNorm(head_dim)
        self.alpha = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        d_world: torch.Tensor,
        m_world: torch.Tensor,
        patch_ij: torch.LongTensor,
        patch_hw: torch.LongTensor,
        raype_token_valid: torch.BoolTensor,
        aug_delta: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Add RayPE to q / k.

        Padded mode: q, k are ``[B, H, N, D]``; d_world/m_world ``[B, N, 3]``;
        patch_ij/patch_hw ``[B, N, 2]``.

        Packed mode: q, k are ``[L, H, D]``; d_world/m_world ``[L, 3]``;
        patch_ij/patch_hw ``[L, 2]``.
        """
        eps = 1e-6
        d_world, m_world = d_world.float(), m_world.float()
        m_norm = m_world.norm(dim=-1, keepdim=True).clamp_min(eps)
        m_hat = m_world / m_norm
        s = torch.log(m_norm)

        f_q = torch.cat([d_world, m_hat, s], dim=-1)
        f_k = torch.cat([m_hat, d_world, s], dim=-1)

        s_gate = s + aug_delta if aug_delta is not None else s
        g = torch.sigmoid(self.G_s(s_gate.to(self.G_s[0].weight.dtype)))

        image_mask = (
            (patch_ij[..., 0] >= 0) & (patch_hw[..., 0] > 0)
            & raype_token_valid.to(patch_ij.device)
        ).unsqueeze(-1)

        pe_q = torch.where(image_mask, g * self.N_q(self.E_q(f_q.to(self.E_q.weight.dtype))), 0.0)
        pe_k = torch.where(image_mask, g * self.N_k(self.E_k(f_k.to(self.E_k.weight.dtype))), 0.0)

        pe_q = pe_q.to(q.dtype)
        pe_k = pe_k.to(k.dtype)

        if q.dim() == 4:
            pe_q = pe_q.unsqueeze(1)  # [B, 1, N, D]
            pe_k = pe_k.unsqueeze(1)
        elif q.dim() == 3:
            pe_q = pe_q.unsqueeze(1)  # [L, 1, D]
            pe_k = pe_k.unsqueeze(1)
        else:
            raise ValueError(f"RayPELayer: unsupported q.dim()={q.dim()}")

        alpha = self.alpha.to(q.dtype)
        return q + alpha * pe_q, k + alpha * pe_k
