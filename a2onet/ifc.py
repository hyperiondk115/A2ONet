import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveIntensityCollapse(nn.Module):
    def __init__(self, k_init=1.0, k_min=0.5, eps=1e-8):
        super().__init__()
        self.k_min = float(k_min)
        self.eps = float(eps)
        k_raw_init = math.log(math.exp(max(k_init - self.k_min, 1e-6)) - 1.0)
        self.k_raw = nn.Parameter(torch.tensor(k_raw_init, dtype=torch.float32))

    def forward(self, intensity):
        k = self.k_min + F.softplus(self.k_raw)
        collapsed = torch.sin(0.5 * math.pi * intensity).clamp_min(0.0)
        collapsed = (collapsed + self.eps).pow(1.0 / k)
        return collapsed, k


class IFCBlock(nn.Module):
    def __init__(self, l_min=0.2, g_max=3.0, head_ch=32, down_stride=8, eps=1e-4):
        super().__init__()
        self.l_min = float(l_min)
        self.g_max = float(g_max)
        self.eps = float(eps)

        self.collapse = AdaptiveIntensityCollapse(k_init=1.0, k_min=0.5, eps=1e-8)

        layers = []
        in_ch = 4
        for _ in range(int(round(math.log2(down_stride)))):
            layers += [
                nn.Conv2d(in_ch, head_ch, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, head_ch),
                nn.ReLU(inplace=True),
            ]
            in_ch = head_ch
        layers += [
            nn.Conv2d(head_ch, head_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(8, head_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(head_ch, 1, kernel_size=1, stride=1, padding=0, bias=True),
        ]
        self.L_head = nn.Sequential(*layers)

        self.alpha_raw = nn.Parameter(torch.tensor(-10.0, dtype=torch.float32))
        self.beta_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    @staticmethod
    def _coord_channels(B, H, W, device, dtype):
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype),
            torch.linspace(-1.0, 1.0, W, device=device, dtype=dtype),
            indexing="ij",
        )
        rr = torch.sqrt(xx * xx + yy * yy).clamp_max(1.5)
        x = xx.view(1, 1, H, W).expand(B, 1, H, W)
        y = yy.view(1, 1, H, W).expand(B, 1, H, W)
        r = rr.view(1, 1, H, W).expand(B, 1, H, W)
        return x, y, r

    def forward(self, rgb):
        rgb01 = rgb.clamp(0.0, 1.0)
        B, _, H, W = rgb01.shape
        I = rgb01.max(dim=1, keepdim=True).values

        Ic, k = self.collapse(I)
        x, y, r = self._coord_channels(B, H, W, rgb01.device, rgb01.dtype)
        inp = torch.cat([Ic, x, y, r], dim=1)

        L = self.L_head(inp)
        L = F.interpolate(L, size=(H, W), mode="bilinear", align_corners=False)
        L = torch.sigmoid(L)
        L = self.l_min + (1.0 - self.l_min) * L

        I_norm = I / (L + self.eps)
        beta = 1.0 + 0.1 * torch.tanh(self.beta_raw)
        I_hat = I_norm.clamp_min(self.eps).pow(beta)

        g_raw = I_hat / (I + self.eps)
        alpha = torch.sigmoid(self.alpha_raw)
        g = 1.0 + alpha * (g_raw - 1.0)
        g = g.clamp(1.0, self.g_max)

        rgb_hat = (rgb01 * g).clamp(0.0, 1.0)
        aux = {"L": L, "gain": g, "k": k, "alpha": alpha}
        return rgb_hat, aux
