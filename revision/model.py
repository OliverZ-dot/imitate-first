"""All arms observe exactly three frames. The four main contrasts share every parameter."""
import torch
from torch import nn
from ti_jepa.models import (LeWMStyleEncoder, HistoryPredictor, RecurrentPredictor,
                            TIJEPAEncoder, TIJEPAPredictor)

ARMS = ("history", "delta", "residual", "inertia", "inertia_rate", "gru", "ti", "attention")
DIM = 8


class Attention(nn.Module):
    """Two causal self-attention blocks. Add current control to the last token."""
    def __init__(self, action):
        super().__init__()
        self.input = nn.Linear(DIM, 64)
        self.pos = nn.Parameter(torch.randn(1, 3, 64)*0.1)
        self.control = nn.Linear(action, 64)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(
            64, 4, 128, dropout=0., batch_first=True, norm_first=True) for _ in range(2)])
        self.out = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, DIM))
        self.register_buffer("mask", torch.triu(torch.ones(3, 3, dtype=torch.bool), 1))

    def forward(self, z, action):
        inp = self.input(z) + self.pos
        x = torch.cat((inp[:, :2], inp[:, 2:] + self.control(action)[:, None]), 1)
        for block in self.blocks:
            # Explicit attention avoids a backend-specific fused SDPA kernel.
            u = block.norm1(x)
            attn = block.self_attn
            qkv = nn.functional.linear(u, attn.in_proj_weight, attn.in_proj_bias)
            q, k, v = (m.reshape(-1, 3, 4, 16).transpose(1, 2) for m in qkv.chunk(3, -1))
            logits = (q @ k.transpose(-1, -2)) * .25
            weights = logits.masked_fill(self.mask, -torch.inf).softmax(-1)
            x = x + attn.out_proj((weights @ v).transpose(1, 2).reshape(-1, 3, 64))
            x = x + block.linear2(block.activation(block.linear1(block.norm2(x))))
        return self.out(x[:, -1])


class World(nn.Module):
    def __init__(self, arm, action):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        if arm == "ti":
            self.encoder = TIJEPAEncoder(q_dim=DIM, v_dim=DIM)
            self.pred = TIJEPAPredictor(DIM, DIM, action)
        else:
            self.encoder = LeWMStyleEncoder(z_dim=DIM)
            if arm == "gru":
                self.pred = RecurrentPredictor(DIM, 3, action, DIM, hidden=128)
            elif arm == "attention":
                self.pred = Attention(action)
            else:
                self.pred = HistoryPredictor(DIM, 3, action, DIM)

    def encode(self, frames):
        # uint8 (..., H, W, C). One forward pass per unique frame in a window.
        x = frames.reshape(-1, *frames.shape[-3:]).permute(0, 3, 1, 2).float() / 255.
        net = self.encoder.encode_pose if self.arm == "ti" else self.encoder
        return net(x).reshape(*frames.shape[:-3], DIM)

    def roll(self, z, actions, motion=None):
        """B x 3 x D pose history, B x H x A actions -> future poses and optional TI state."""
        if z.shape[1] != 3:
            raise ValueError("history must have length 3")
        qs, rates = [], []
        if self.arm == "ti" and motion is None:
            motion = self.encoder.encode_motion_from_poses(z)
        for a in actions.unbind(1):
            last = z[:, -1]
            if self.arm == "ti":
                q, motion = self.pred(last, motion, a)
                rates.append(motion)
            else:
                x = z
                if self.arm in ("delta", "inertia", "inertia_rate"):
                    x = torch.cat((z[:, 1:] - z[:, :-1], z[:, -1:]), 1)
                q = self.pred(x, a)
                if self.arm == "residual":
                    q = last + q
                if self.arm in ("inertia", "inertia_rate"):
                    q = last + (last - z[:, -2]) + q
            z = torch.cat((z[:, 1:], q[:, None]), 1)
            qs.append(q)
        return torch.stack(qs, 1), torch.stack(rates, 1) if rates else None

    def loss(self, frames, actions, regularizer):
        z = self.encode(frames)
        pred, rates = self.roll(z[:, :3], actions)
        error = pred - z[:, 3:]
        pose = error.square().mean()
        reg = regularizer(z)
        # The characteristic-function loss has a flat stationary point at zero.
        # One common per-coordinate variance floor for every arm.
        std = z.flatten(0, 1).std(0)
        loss = pose + reg + .5 * (.75 - std).clamp(min=0.).mean()
        if self.arm == "ti":
            targets = torch.stack([self.encoder.encode_motion_from_poses(z[:, i:i+3])
                                   for i in range(actions.shape[1]+1)], 1)
            loss = loss + (rates-targets[:, 1:]).square().mean()
            loss = loss + 0.1 * (1 - targets.flatten(0, 1).std(0).mean()).clamp(min=0.)
        if self.arm == "inertia_rate":
            # The first increment is redundant given the last true observation.
            # Later increments constrain changes in *free-running* forecast errors.
            if error.shape[1] < 2:
                raise ValueError("the rate ablation requires at least two steps")
            loss = loss + (error[:, 1:] - error[:, :-1]).square().mean()
        return loss, pose, reg, std.detach().mean()
