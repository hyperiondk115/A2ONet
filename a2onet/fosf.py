import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicConv2d(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, gn_groups=8):
        super().__init__()
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        g = min(gn_groups, out_planes)
        while g > 1 and (out_planes % g) != 0:
            g -= 1
        self.norm = nn.GroupNorm(g, out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.norm(self.conv(x)))


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, kernel_size=1, bias=False)
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, kernel_size=1, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x):
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu(self.fc1(self.max_pool(x))))
        return torch.sigmoid(avg_out + max_out) * x


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False)

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = self.conv(torch.cat([avg_out, max_out], dim=1))
        return torch.sigmoid(out) * x


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.channel_attention = ChannelAttention(in_planes, ratio=ratio)
        self.spatial_attention = SpatialAttention(kernel_size=kernel_size)
        self.conv = BasicConv2d(2 * in_planes, in_planes, 3, 1, 1)

    def forward(self, x):
        return self.spatial_attention(self.channel_attention(x))


class FOSF(nn.Module):
    def __init__(self, in_channels, out_channels, reduction=16,
                 orientations=(0, math.pi / 4, math.pi / 2, 3 * math.pi / 4),
                 gabor_ksize=7, gabor_sigma=2.0, gabor_lambd=4.0, gabor_gamma=0.5, gabor_psi=0.0):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        self.conv_in = BasicConv2d(in_channels, out_channels, kernel_size=1, padding=0)
        self.conv_down1 = nn.Conv2d(out_channels, 1, kernel_size=1, padding=0)
        self.conv_down2 = nn.Conv2d(out_channels, 1, kernel_size=1, padding=0)
        self.conv_wt = nn.Conv2d(1, 1, kernel_size=1, padding=0)
        self.conv_edge = nn.Conv2d(1, out_channels, kernel_size=1, padding=0)
        self.conv_up = BasicConv2d(2, out_channels, kernel_size=1, padding=0)
        self.conv_combine = nn.Conv2d(2 * out_channels, out_channels, kernel_size=1, padding=0)
        self.conv_out = BasicConv2d(out_channels, out_channels, kernel_size=1, padding=0)
        self.cbam = CBAM(out_channels, reduction, kernel_size=7)

        self.theta_values = list(orientations)
        self.T = len(self.theta_values)
        self.gabor_ksize = gabor_ksize

        haar = torch.tensor([
            [[[1., 1.], [1., 1.]]],
            [[[1., -1.], [1., -1.]]],
            [[[1., 1.], [-1., -1.]]],
            [[[1., -1.], [-1., 1.]]],
        ]) * 0.5
        self.register_buffer("haar_w", haar)

        gabor_w = torch.cat([
            self._gabor_kernel(gabor_ksize, gabor_sigma, theta, gabor_lambd, gabor_gamma, gabor_psi)
            for theta in self.theta_values
        ], dim=0)
        self.register_buffer("gabor_w", gabor_w)

        self.subband_gate = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 3, kernel_size=1, bias=True),
        )
        self.gabor_gate = nn.Sequential(
            nn.Conv2d(self.T + 1, 16, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, self.T, kernel_size=1, bias=True),
        )
        self.aw_gate = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=1, bias=True),
        )

    @staticmethod
    def _gabor_kernel(kernel_size, sigma, theta, lambd, gamma, psi):
        theta = torch.tensor(theta, dtype=torch.float32)
        psi = torch.tensor(psi, dtype=torch.float32)
        half = kernel_size // 2
        x = torch.arange(-half, half + 1, dtype=torch.float32)
        y = torch.arange(-half, half + 1, dtype=torch.float32)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        x_theta = xx * torch.cos(theta) + yy * torch.sin(theta)
        y_theta = -xx * torch.sin(theta) + yy * torch.cos(theta)
        gb = torch.exp(-0.5 * (x_theta ** 2 / sigma ** 2 + y_theta ** 2 / (sigma / gamma) ** 2)) * \
            torch.cos(2 * math.pi * x_theta / lambd + psi)
        return gb.unsqueeze(0).unsqueeze(0)

    def gabor_multi(self, x):
        w = self.gabor_w.to(device=x.device, dtype=x.dtype)
        return F.conv2d(x, w, padding=self.gabor_ksize // 2)

    def wavelet_transform(self, x):
        w = self.haar_w.to(device=x.device, dtype=x.dtype)
        y = F.conv2d(x, w, stride=2, padding=0)
        return y[:, 0:1], y[:, 1:2], y[:, 2:3], y[:, 3:4]

    def forward(self, x):
        x = self.conv_in(x)
        X = self.upsample(x)

        x_in = self.conv_down1(x)
        X_in = self.conv_down2(X)

        cA, cH, cV, cD = self.wavelet_transform(X_in)

        absH, absV, absD = torch.abs(cH), torch.abs(cV), torch.abs(cD)
        w = F.softmax(self.subband_gate(torch.cat([absH, absV, absD, x_in], dim=1)), dim=1)
        HF = w[:, 0:1] * absH + w[:, 1:2] * absV + w[:, 2:3] * absD
        edge_features = self.conv_edge(HF)

        G_multi = self.gabor_multi(x_in)
        pi = F.softmax(self.gabor_gate(torch.cat([G_multi, x_in], dim=1)), dim=1)
        G_sel = torch.sigmoid((pi * G_multi).sum(dim=1, keepdim=True))

        wt = self.conv_wt(cA)
        ab = F.softmax(self.aw_gate(torch.cat([wt, G_sel, x_in], dim=1)), dim=1)
        fusion = self.conv_up(torch.cat([ab[:, 0:1] * wt, ab[:, 1:2] * G_sel], dim=1))

        edge_mod = edge_features * (1.0 + torch.sigmoid(x))
        fusion = self.conv_combine(torch.cat([fusion, edge_mod], dim=1))

        return self.conv_out(self.cbam(fusion))
