"""Portable Mamba-3 SISO, following state-spaces/mamba's test_mamba3_siso.py recurrence."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def rotate(x, phase):
    a, b = x[..., ::2], x[..., 1::2]
    cos, sin = phase.cos(), phase.sin()
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


def scan(q, k, v, log_decay, dt, trap, chunk=64):
    """B,H,L,D tensors. Accumulate bounded local matrices and carry state across chunks."""
    gamma = dt * trap
    # A previous-token contribution first appears at t+1. Fold it into
    # token t's state update, subtracting it from the diagonal readout.
    next_weight = F.pad((dt * (1 - trap))[..., 1:], (0, 1))
    weighted = (gamma + next_weight).unsqueeze(-1) * v
    correction = (q * k).sum(-1) * next_weight
    state = k.new_zeros(*k.shape[:2], k.size(-1), v.size(-1))
    outputs = []
    for start in range(0, q.size(2), chunk):
        part = slice(start, start + chunk)
        queries, keys, values = q[:, :, part], k[:, :, part], weighted[:, :, part]
        log = log_decay[:, :, part].cumsum(-1)
        decay = (log.unsqueeze(-1) - log.unsqueeze(-2)).clamp_max(0).exp().tril()
        local = ((queries @ keys.transpose(-1, -2)) * decay) @ values
        outputs.append(local + (queries @ state) * log.exp().unsqueeze(-1))
        end = log[..., -1:]
        tail = values * (end - log).exp().unsqueeze(-1)
        state = state * end.exp().unsqueeze(-1) + keys.transpose(-1, -2) @ tail
    return torch.cat(outputs, 2) - correction.unsqueeze(-1) * v


class SISO(nn.Module):
    def __init__(self, width=96, heads=4, state=16):
        super().__init__()
        self.heads = heads
        self.sizes = [width, width, state, state, heads, heads, heads, state // 2]
        self.proj = nn.Linear(width, sum(self.sizes), bias=False)
        self.scale = nn.Parameter(torch.ones(2, state))
        self.bias = nn.Parameter(torch.ones(2, heads, 1, state))
        self.dt_bias = nn.Parameter(torch.linspace(-4.6, -2.25, heads))
        self.skip = nn.Parameter(torch.ones(heads, 1, 1))
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        gate, v, k, q, step, rate, trap, angle = self.proj(x).split(self.sizes, -1)
        dt = F.softplus(step + self.dt_bias).transpose(1, 2)
        decay = rate.relu() + (1 - rate.clamp_max(0)).reciprocal()
        log_decay = -decay.clamp_min(1e-4).transpose(1, 2) * dt
        phase = (angle.tanh()[:, None] * math.pi * dt.unsqueeze(-1)).cumsum(2)

        def normalized(tensor, i):
            rms = (tensor.square().mean(-1, keepdim=True) + 1e-5).rsqrt()
            return rotate((tensor * rms * self.scale[i])[:, None] + self.bias[i], phase)

        values = v.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        y = scan(normalized(q, 0), normalized(k, 1), values, log_decay, dt, trap.sigmoid().transpose(1, 2))
        y = (y + values * self.skip).transpose(1, 2).flatten(2)
        return self.out(y * F.silu(gate))


class SoluBat3(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.embedding = nn.Embedding(22, 48, padding_idx=0)
        self.local = nn.Conv1d(48, width, 7, padding=3)
        self.compress = nn.Linear(width * 2, width)
        self.norm = nn.LayerNorm(width)
        self.mixer = SISO(width)
        self.combine = nn.Sequential(nn.Linear(width * 2, width), nn.Dropout(.15))
        self.weight = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        self.head = nn.Sequential(nn.LayerNorm(width * 2 + 22), nn.Linear(width * 2 + 22, 96),
                                  nn.GELU(), nn.Dropout(.3), nn.Linear(96, 1))

    def forward(self, tokens):
        tokens = F.pad(tokens, (0, -tokens.size(1) % 4))
        valid = tokens.ne(0)
        length = valid.sum(1)
        h = F.gelu(self.local(self.embedding(tokens).transpose(1, 2))).transpose(1, 2)
        groups = valid.unflatten(1, (-1, 4))
        count = groups.sum(2, keepdim=True)
        mask = count.gt(0)
        h = h.unflatten(1, (-1, 4))
        mean = (h * groups[..., None]).sum(2) / count.clamp_min(1)
        peak = h.masked_fill(~groups[..., None], -torch.inf).amax(2).masked_fill(~mask, 0)
        pooled = self.compress(torch.cat([mean, peak], -1))
        x = self.norm(pooled)
        pos = torch.arange(x.size(1), device=x.device)[None, :, None]
        reverse = torch.where(mask, mask.sum(1, keepdim=True) - 1 - pos, pos).expand_as(x)
        left, right = self.mixer(torch.cat([x, x.gather(1, reverse)])).chunk(2)
        x = pooled + self.combine(torch.cat([left, right.gather(1, reverse)], -1))
        weights = self.weight(x).masked_fill(~mask, -torch.inf).softmax(1)
        summary = torch.cat([(weights * x).sum(1), (mask * x).sum(1) / mask.sum(1)], -1)
        counts = h.new_zeros(tokens.size(0), 22).scatter_add_(1, tokens, valid.float())
        composition = counts[:, 1:] / length[:, None] * 10
        size = (length.float().log() - 5.5)[:, None]
        return self.head(torch.cat([summary, composition, size], -1)).squeeze(-1)


class HybridBlock(nn.Module):
    """Pre-normalized local/global mixing followed by a gated feed-forward layer."""
    def __init__(self, width, use_ssm):
        super().__init__()
        self.use_ssm = use_ssm
        self.norm = nn.LayerNorm(width)
        if use_ssm:
            self.ssm = SISO(width, heads=4, state=32)
            self.project = nn.Linear(2 * width, width)
        else:
            self.qkv = nn.Linear(width, 3 * width)
            self.project = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width),
                                nn.GLU(), nn.Dropout(.15), nn.Linear(2 * width, width))
        self.dropout = nn.Dropout(.15)

    def forward(self, x, valid, reverse):
        z = self.norm(x)
        if self.use_ssm:
            # Keep recurrent decay, phase accumulation and readout in FP32.
            with torch.autocast(device_type=x.device.type, enabled=False):
                both = torch.cat([z, z.gather(1, reverse)]).float()
                left, right = self.ssm(both).chunk(2)
            mixed = torch.cat([left, right.gather(1, reverse)], -1)
        else:
            q, k, v = self.qkv(z).unflatten(-1, (3, 4, -1)).permute(2, 0, 3, 1, 4)
            mixed = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
            mixed = mixed.transpose(1, 2).flatten(2)
        x = x + self.dropout(self.project(mixed))
        return x + self.dropout(self.ff(x))


class Hybrid3070(nn.Module):
    def __init__(self, width=192):
        super().__init__()
        self.embedding = nn.Embedding(22, 64, padding_idx=0)
        self.stems = nn.ModuleList(nn.Conv1d(64, 64, k, padding=k//2) for k in (3, 7, 15))
        self.reduce = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, width), nn.Dropout(.15))
        self.blocks = nn.ModuleList(HybridBlock(width, use_ssm) for use_ssm in (True, False, True))
        self.norm = nn.LayerNorm(width)
        self.pool = nn.Linear(width, 1)
        self.head = nn.Sequential(nn.LayerNorm(2 * width + 22), nn.Linear(2 * width + 22, 128),
                                  nn.GELU(), nn.Dropout(.35), nn.Linear(128, 1))

    def forward(self, tokens):
        tokens = F.pad(tokens, (0, -tokens.size(1) % 4))
        present = tokens.ne(0)
        length = present.sum(1, keepdim=True)
        embedded = self.embedding(tokens).transpose(1, 2)
        if self.training:
            local = torch.cat([stem(embedded) for stem in self.stems], 1)
        else:
            # TF32 convolution rounding depends on the padded batch shape.
            with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):
                local = torch.cat([stem(embedded) for stem in self.stems], 1)
        local = F.gelu(local)
        grouped = local.transpose(1, 2).unflatten(1, (-1, 4))
        mask = present.unflatten(1, (-1, 4)).unsqueeze(-1)
        count = mask.sum(2)
        valid = count.squeeze(-1).gt(0)
        mean = (grouped * mask).sum(2) / count.clamp_min(1)
        peak = grouped.masked_fill(~mask, -torch.inf).amax(2).masked_fill(count.eq(0), 0)
        x = self.reduce(torch.cat([mean, peak], -1))
        pos = torch.arange(x.size(1), device=x.device)
        reverse = torch.where(valid, valid.sum(1, keepdim=True)-1-pos, pos).unsqueeze(-1).expand_as(x)
        for block in self.blocks:
            x = block(x, valid, reverse)
        x = self.norm(x)
        weights = self.pool(x).masked_fill(~valid[..., None], -torch.inf).softmax(1)
        attended = (weights * x).sum(1)
        average = (x * count).sum(1) / length
        counts = torch.zeros(len(tokens), 22, device=x.device).scatter_add_(1, tokens, present.float())
        composition = counts[:, 1:] / length * 10
        return self.head(torch.cat([attended, average, composition, length.float().log()-5.5], -1)).squeeze(-1)


MODELS = {"tiny": SoluBat3, "hybrid3070": Hybrid3070}
