"""
mamba_pure_pytorch.py - Pure PyTorch Mamba block (no CUDA compile dependency)

Source reference (Apache 2.0):
  - state-spaces/mamba/mamba_ssm/ops/selective_scan_interface.py (Tri Dao, Albert Gu, 2023)
  - state-spaces/mamba/mamba_ssm/modules/mamba_simple.py (Tri Dao, Albert Gu, 2023)

Substitutions:
  - selective_scan_fn (CUDA) -> selective_scan_ref (PyTorch ref)
  - causal_conv1d_fn (CUDA) -> causal_conv1d_fn_pure (PyTorch conv1d + causal padding)
  - removed inference_params / step / use_fast_path (inference-only optimization)

Deps: torch >= 1.12, einops (pip install einops)

MulEMO Project Contributors (anonymous)
"""

from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat


__all__ = ['Mamba', 'selective_scan_ref', 'causal_conv1d_fn_pure']


# ============================================================
# 1. causal_conv1d pure-PyTorch (replaces mamba_ssm CausalConv1dFn CUDA)
# ============================================================
def causal_conv1d_fn_pure(x, weight, bias=None, activation=None):
    """
    Args:
        x:        (B, D, L)
        weight:   (D, W)
        bias:     (D,)
        activation: 'silu' | 'swish' | 'gelu' | None
    Returns:
        out:      (B, D, L)
    """
    D, W = weight.shape
    # Left-pad kernel_size-1 (causal property)
    x = F.pad(x, (W - 1, 0))
    x = F.conv1d(x, weight.unsqueeze(1), bias=bias, groups=D)
    if activation in ('silu', 'swish'):
        x = F.silu(x)
    elif activation == 'gelu':
        x = F.gelu(x)
    return x


# ============================================================
# 2. selective_scan_ref (from mamba_ssm/ops/selective_scan_interface.py)
# ============================================================
def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                       delta_softplus=False, return_last_state=False):
    """
    u:  (B, D, L)
    delta: (B, D, L)
    A:  (D, N)               real (non-complex)
    B:  (D, N) | (B, N, L)
    C:  (D, N) | (B, N, L)
    D:  (D,)                  skip
    z:  (B, D, L)             gate
    delta_bias: (D,)
    delta_softplus: bool
    out: (B, D, L)
    """
    dtype_in = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)

    batch, dim, dstate = u.shape[0], A.shape[0], A.shape[1]
    is_variable_B = B.dim() >= 3
    is_variable_C = C.dim() >= 3

    B = B.float()
    C = C.float()

    deltaA = torch.exp(torch.einsum('bdl,dn->bdln', delta, A))
    if not is_variable_B:
        deltaB_u = torch.einsum('bdl,dn,bdl->bdln', delta, B, u)
    else:
        deltaB_u = torch.einsum('bdl,bnl,bdl->bdln', delta, B, u)

    x = A.new_zeros((batch, dim, dstate))
    ys = []
    for i in range(u.shape[2]):
        x = deltaA[:, :, i] * x + deltaB_u[:, :, i]
        if not is_variable_C:
            y = torch.einsum('bdn,dn->bd', x, C)
        else:
            y = torch.einsum('bdn,bn->bd', x, C[:, :, i])
        ys.append(y)
    y = torch.stack(ys, dim=2)  # (B, D, L)

    out = y if D is None else y + u * rearrange(D, "d -> d 1")

    if z is not None:
        out = out * F.silu(z)

    out = out.to(dtype=dtype_in)
    return out


# ============================================================
# 3. Mamba block - same interface as mamba_ssm.Mamba, pure PyTorch
# ============================================================
class Mamba(nn.Module):
    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        device=None,
        dtype=None,
        **kwargs,  # absorb inference-only kwargs from mamba_ssm.Mamba
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)

        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
        )

        self.activation = "silu"
        self.act = nn.SiLU()

        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True, **factory_kwargs)

        dt_init_std = self.dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(self.d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        self.dt_proj.bias._no_reinit = True

        A = repeat(
            torch.arange(1, self.d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=self.d_inner,
        ).contiguous()
        A_log = torch.log(A)
        self.A_log = nn.Parameter(A_log)
        self.A_log._no_weight_decay = True

        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)

    def forward(self, hidden_states):
        """
        hidden_states: (B, L, D)
        Returns:        (B, L, D)
        """
        batch, seqlen, dim = hidden_states.shape
        assert seqlen >= 1, "seqlen must be >= 1"

        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        x, z = xz.chunk(2, dim=1)

        x = causal_conv1d_fn_pure(
            x=x,
            weight=rearrange(self.conv1d.weight, "d 1 w -> d w"),
            bias=self.conv1d.bias,
            activation=self.activation,
        )
        x = x[..., :seqlen]

        x_dbl = self.x_proj(rearrange(x, "b d l -> (b l) d"))
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj.weight @ dt.t()
        dt = rearrange(dt, "d (b l) -> b d l", l=seqlen)
        B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen).contiguous()
        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen).contiguous()

        A = -torch.exp(self.A_log.float())
        y = selective_scan_ref(
            x, dt, A, B, C,
            self.D.float(),
            z=z,
            delta_bias=self.dt_proj.bias.float(),
            delta_softplus=True,
        )
        y = rearrange(y, "b d l -> b l d")
        out = self.out_proj(y)
        return out
