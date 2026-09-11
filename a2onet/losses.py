import torch
import torch.nn as nn
import torch.nn.functional as F


def dice_loss(logits, target, smooth=1e-5):
    prob = F.softmax(logits, dim=1)
    inter = (prob * target).sum(dim=(2, 3))
    union = (prob + target).sum(dim=(2, 3))
    return (1 - (2 * inter + smooth) / (union + smooth)).mean()


def tv_loss(x):
    return (x[..., 1:] - x[..., :-1]).abs().mean() + (x[..., 1:, :] - x[..., :-1, :]).abs().mean()


def soft_erode(img):
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skel(img, iters=10):
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters - 1):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftCLDiceLoss(nn.Module):
    def __init__(self, skel_iters=6, smooth=1e-6):
        super().__init__()
        self.skel_iters = skel_iters
        self.smooth = smooth

    def forward(self, pred, gt):
        pred = pred.clamp(0.0, 1.0)
        gt = gt.clamp(0.0, 1.0)
        skel_pred = soft_skel(pred, self.skel_iters)
        skel_gt = soft_skel(gt, self.skel_iters)
        dims = (2, 3)
        tprec = ((skel_pred * gt).sum(dims) + self.smooth) / (skel_pred.sum(dims) + self.smooth)
        tsens = ((skel_gt * pred).sum(dims) + self.smooth) / (skel_gt.sum(dims) + self.smooth)
        cldice = (2.0 * tprec * tsens + self.smooth) / (tprec + tsens + self.smooth)
        return (1.0 - cldice).mean()


class A2OCriterion(nn.Module):
    def __init__(self, epochs, lambda_illum=0.01, w_curve_max=0.2, warmup_ratio=0.1, ramp_ratio=0.1,
                 fusion_start_epoch=10, fusion_warmup_epochs=10, skel_iters=6):
        super().__init__()
        self.epochs = epochs
        self.lambda_illum = lambda_illum
        self.w_curve_max = w_curve_max
        self.warmup = int(epochs * warmup_ratio)
        self.ramp = int(epochs * ramp_ratio)
        self.fusion_start_epoch = fusion_start_epoch
        self.fusion_warmup_epochs = fusion_warmup_epochs
        self.bce = nn.BCEWithLogitsLoss()
        self.cldice = SoftCLDiceLoss(skel_iters=skel_iters)

    def fusion_alpha(self, epoch):
        if epoch < self.fusion_start_epoch:
            return 0.0
        if self.fusion_warmup_epochs <= 0:
            return 1.0
        return float(min(1.0, (epoch - self.fusion_start_epoch) / float(self.fusion_warmup_epochs)))

    def curve_weight(self, epoch):
        if epoch < self.warmup:
            return 0.0
        if self.ramp <= 0 or epoch >= self.warmup + self.ramp:
            return self.w_curve_max
        return self.w_curve_max * float(epoch - self.warmup) / float(self.ramp)

    @staticmethod
    def stage_weights(epoch):
        if epoch < 15:
            return (0.0, 0.0, 0.2, 1.0)
        if epoch < 30:
            return (0.05, 0.1, 0.3, 1.0)
        return (0.1, 0.2, 0.4, 1.0)

    def forward(self, outputs, target, epoch):
        logits = outputs['mask_out']
        seg_loss = dice_loss(logits, target) + self.bce(logits, target)

        illum_loss = self.lambda_illum * (tv_loss(outputs['illum_L']) + (outputs['illum_gain'] - 1.0).abs().mean())

        gt_curve = target[:, 1:].float()
        curve_loss = logits.new_zeros(())
        for w, i in zip(self.stage_weights(epoch), range(1, 5)):
            pred = outputs[f'curve_map_{i}']
            gt = F.interpolate(gt_curve, size=pred.shape[-2:], mode='bilinear', align_corners=False)
            curve_loss = curve_loss + w * self.cldice(pred, gt)

        total = seg_loss + illum_loss + self.curve_weight(epoch) * curve_loss
        return total, {'seg': seg_loss.detach(), 'curve': curve_loss.detach(), 'illum': illum_loss.detach()}
