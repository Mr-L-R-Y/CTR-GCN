import math

import torch
import torch.nn as nn


def import_class(name):
    components = name.split(".")
    mod = __import__(components[0])
    for comp in components[1:]:
        mod = getattr(mod, comp)
    return mod


class SpatialTopologyAttention(nn.Module):
    def __init__(self, channels, num_point, num_heads=4, reduction=4, attn_drop=0.0):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        attn_channels = max(channels // reduction, num_heads)
        attn_channels = math.ceil(attn_channels / num_heads) * num_heads
        self.num_heads = num_heads
        self.head_dim = attn_channels // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(channels, attn_channels, bias=False)
        self.k = nn.Linear(channels, attn_channels, bias=False)
        self.v = nn.Linear(channels, channels, bias=False)
        self.proj = nn.Linear(channels, channels)
        self.attn_drop = nn.Dropout(attn_drop)
        self.topology_bias = nn.Parameter(torch.zeros(num_heads, num_point, num_point))

    def forward(self, x, adjacency=None):
        n, c, t, v = x.shape
        tokens = x.permute(0, 2, 3, 1).reshape(n * t, v, c)
        q = self.q(tokens).view(n * t, v, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(tokens).view(n * t, v, self.num_heads, self.head_dim).transpose(1, 2)
        value = self.v(tokens).view(n * t, v, self.num_heads, c // self.num_heads).transpose(1, 2)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn + self.topology_bias.unsqueeze(0)
        if adjacency is not None:
            attn = attn + adjacency.to(attn.device, attn.dtype).unsqueeze(0).unsqueeze(0)
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = torch.matmul(attn, value).transpose(1, 2).reshape(n * t, v, c)
        out = self.proj(out)
        return out.view(n, t, v, c).permute(0, 3, 1, 2).contiguous()


class WindowTemporalAttention(nn.Module):
    def __init__(self, channels, num_heads=4, window_size=8, attn_drop=0.0):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.channels = channels
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(channels, channels * 3, bias=False)
        self.proj = nn.Linear(channels, channels)
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x):
        n, c, t, v = x.shape
        pad_t = (self.window_size - t % self.window_size) % self.window_size
        if pad_t:
            x = nn.functional.pad(x, (0, 0, 0, pad_t))
        tp = x.size(2)
        windows = x.permute(0, 3, 2, 1).reshape(n * v, tp // self.window_size, self.window_size, c)
        tokens = windows.reshape(-1, self.window_size, c)
        qkv = self.qkv(tokens).reshape(-1, self.window_size, 3, self.num_heads, self.head_dim)
        q, k, value = qkv.permute(2, 0, 3, 1, 4)
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        out = torch.matmul(attn, value).transpose(1, 2).reshape(-1, self.window_size, c)
        out = self.proj(out)
        out = out.view(n, v, tp, c).permute(0, 3, 2, 1).contiguous()
        return out[:, :, :t]


class DecoupledBlock(nn.Module):
    def __init__(self, channels, num_point, num_heads=4, window_size=8, mlp_ratio=2.0, drop=0.0):
        super().__init__()
        self.s_norm = nn.BatchNorm2d(channels)
        self.spatial = SpatialTopologyAttention(channels, num_point, num_heads=num_heads, attn_drop=drop)
        self.t_norm = nn.BatchNorm2d(channels)
        self.temporal = WindowTemporalAttention(channels, num_heads=num_heads, window_size=window_size, attn_drop=drop)
        hidden = int(channels * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Dropout(drop),
        )

    def forward(self, x, adjacency=None):
        x = x + self.spatial(self.s_norm(x), adjacency=adjacency)
        x = x + self.temporal(self.t_norm(x))
        x = x + self.ffn(x)
        return x


class Model(nn.Module):
    def __init__(
        self,
        num_class=60,
        num_point=25,
        num_person=2,
        graph=None,
        graph_args=None,
        in_channels=3,
        embed_dim=96,
        depth=4,
        num_heads=4,
        window_size=8,
        drop_out=0.0,
    ):
        super().__init__()
        graph_args = graph_args or {}
        if graph is None:
            raise ValueError("graph must be provided")
        Graph = import_class(graph)
        self.graph = Graph(**graph_args)
        self.num_point = num_point
        self.num_person = num_person
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)
        self.input_proj = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=1),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        adjacency = torch.from_numpy(self.graph.A.sum(0) > 0).float()
        adjacency = torch.where(adjacency > 0, torch.zeros_like(adjacency), torch.full_like(adjacency, -100.0))
        self.register_buffer("adjacency_bias", adjacency)
        self.blocks = nn.ModuleList(
            [
                DecoupledBlock(
                    embed_dim,
                    num_point=num_point,
                    num_heads=num_heads,
                    window_size=window_size,
                    drop=drop_out,
                )
                for _ in range(depth)
            ]
        )
        self.drop = nn.Dropout(drop_out) if drop_out else nn.Identity()
        self.fc = nn.Linear(embed_dim, num_class)

    def forward(self, x):
        if len(x.shape) == 3:
            n, t, vc = x.shape
            x = x.view(n, t, self.num_point, -1).permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
        n, c, t, v, m = x.size()
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(n, m * v * c, t)
        x = self.data_bn(x)
        x = x.view(n, m, v, c, t).permute(0, 1, 3, 4, 2).contiguous().view(n * m, c, t, v)
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x, adjacency=self.adjacency_bias)
        x = x.mean(dim=(2, 3)).view(n, m, -1).mean(dim=1)
        return self.fc(self.drop(x))
