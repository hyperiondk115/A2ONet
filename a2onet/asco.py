import torch
import torch.nn as nn
import torch.nn.functional as F


def bernstein_quartic(t):
    B0 = (1 - t) ** 4
    B1 = 4 * (1 - t) ** 3 * t
    B2 = 6 * (1 - t) ** 2 * t ** 2
    B3 = 4 * (1 - t) * t ** 3
    B4 = t ** 4
    return torch.stack([B0, B1, B2, B3, B4], dim=-1)


def safe_logit(x, eps=1e-6):
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


class BezierProposer(nn.Module):
    def __init__(self, in_ch, num_classes=3, K=20, N=24):
        super().__init__()
        self.M = num_classes
        self.K = K
        self.N = N
        self.score_head = nn.Conv2d(in_ch, self.M, 1)
        self.offset_head = nn.Conv2d(in_ch, self.M * 10, 1)
        self.register_buffer("bern", bernstein_quartic(torch.linspace(0, 1, N)), persistent=False)

    def forward(self, feat):
        B, C, H, W = feat.shape
        score_logits = self.score_head(feat)
        score_map = torch.sigmoid(score_logits)
        delta = self.offset_head(feat).view(B, self.M, 10, H, W)

        yy, xx = torch.meshgrid(torch.arange(H, device=feat.device), torch.arange(W, device=feat.device), indexing="ij")
        px = (xx + 0.5) / W
        py = (yy + 0.5) / H
        p = torch.stack([px, py], dim=-1).view(1, 1, H, W, 2).expand(B, self.M, H, W, 2)
        logit_p = safe_logit(p)
        logit_p10 = logit_p.unsqueeze(2).repeat(1, 1, 5, 1, 1, 1).reshape(B, self.M, 10, H, W)
        ctrl_unact = delta + logit_p10

        scores, idx = torch.topk(score_map.view(B, self.M, H * W), self.K, dim=-1)
        idx10 = idx.unsqueeze(2).expand(-1, -1, 10, -1)
        gathered = torch.gather(ctrl_unact.view(B, self.M, 10, H * W), 3, idx10)
        gathered = gathered.permute(0, 1, 3, 2).contiguous()
        ctrl_pts = torch.sigmoid(gathered).view(B, self.M, self.K, 5, 2)

        points = (self.bern.view(1, 1, 1, self.N, 5) @ ctrl_pts).squeeze(-2)
        return {
            "score_logits": score_logits,
            "score_map": score_map,
            "ctrl_pts": ctrl_pts,
            "points": points,
            "scores": scores,
            "topk_idx": idx,
        }


class CurveToMaskFusion(nn.Module):
    def __init__(self, feat_ch, num_classes=3, num_samples=32, sigma=2.0):
        super().__init__()
        self.M = num_classes
        self.Ns = num_samples
        self.sigma = sigma
        self.alpha = 1.0
        self.proj = nn.Conv2d(feat_ch, feat_ch, 1)
        self.attn = nn.Sequential(
            nn.Conv2d(feat_ch + self.M, feat_ch, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(feat_ch, feat_ch, 1),
        )
        self.register_buffer("t_vals", torch.linspace(0, 1, num_samples), persistent=False)

    def set_alpha(self, a):
        self.alpha = float(a)

    def _soft_distance_to_curve(self, ctrl_pts, H, W):
        B, M, K, _, _ = ctrl_pts.shape
        bern = bernstein_quartic(self.t_vals).to(ctrl_pts.device).view(1, 1, 1, self.Ns, 5)
        pts = (bern @ ctrl_pts).squeeze(-2)

        yy, xx = torch.meshgrid(
            torch.linspace(0, 1, H, device=ctrl_pts.device),
            torch.linspace(0, 1, W, device=ctrl_pts.device),
            indexing="ij",
        )
        grid = torch.stack([xx, yy], dim=-1).view(1, 1, 1, 1, H, W, 2)
        pts = pts.view(B, M, K, self.Ns, 1, 1, 2)
        dist2 = (grid - pts).pow(2).sum(dim=-1)

        dmin = -torch.logsumexp(-dist2 / (2 * (self.sigma / max(H, W)) ** 2), dim=3)
        dmin = -torch.logsumexp(-dmin, dim=2)
        heat = torch.exp(-dmin)
        heat = heat / (heat.amax(dim=(-2, -1), keepdim=True) + 1e-6)
        return heat

    def forward(self, feat, ctrl_pts):
        B, C, H, W = feat.shape
        curve_field = self._soft_distance_to_curve(ctrl_pts, H, W)
        x = torch.cat([self.proj(feat), curve_field], dim=1)
        gate = torch.sigmoid(self.attn(x))
        return feat * (1.0 + self.alpha * gate), curve_field


class CurveRefineBlock(nn.Module):
    def __init__(self, feat_ch, num_classes=3, num_samples=24, hidden=256, update_score=True, align_corners=True):
        super().__init__()
        self.M = num_classes
        self.Ns = num_samples
        self.update_score = update_score
        self.align_corners = align_corners
        self.register_buffer("bern", bernstein_quartic(torch.linspace(0, 1, num_samples)), persistent=False)

        self.feat_proj = nn.Linear(feat_ch, hidden)
        self.pos_mlp = nn.Sequential(nn.Linear(2, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden))
        self.token_fuse = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden))
        self.ctrl_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 10))
        if self.update_score:
            self.score_head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 1))

    def _sample_mask_feat(self, mask_feat, pts01):
        B, C, H, W = mask_feat.shape
        grid = (pts01 * 2.0 - 1.0).view(B, -1, 1, 2)
        sampled = F.grid_sample(mask_feat, grid, mode="bilinear", padding_mode="border", align_corners=self.align_corners)
        sampled = sampled.squeeze(-1).permute(0, 2, 1).contiguous()
        return sampled.view(B, -1, self.Ns, C)

    def forward(self, ctrl_pts, scores, mask_feat):
        B, M, K, _, _ = ctrl_pts.shape
        pts = (self.bern.to(ctrl_pts.device).view(1, 1, 1, self.Ns, 5) @ ctrl_pts).squeeze(-2)
        feat_s = self._sample_mask_feat(mask_feat, pts).view(B, M, K, self.Ns, -1)
        feat_mean = feat_s.mean(dim=3)
        pos_mean = pts.mean(dim=3)

        tok = self.token_fuse(self.feat_proj(feat_mean) + self.pos_mlp(pos_mean))
        delta = self.ctrl_head(tok).view(B, M, K, 5, 2)
        ctrl_new = torch.sigmoid(safe_logit(ctrl_pts) + delta)

        if self.update_score:
            ds = self.score_head(tok).squeeze(-1)
            scores_new = scores + ds if scores is not None else ds
            return ctrl_new, scores_new
        return ctrl_new, scores
