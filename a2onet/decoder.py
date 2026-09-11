import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Sequential):
    def __init__(self, channels_in, channels_out, kernel_size, activation=nn.ReLU(inplace=True), stride=1):
        super().__init__()
        self.add_module('conv', nn.Conv2d(channels_in, channels_out, kernel_size=kernel_size,
                                          padding=kernel_size // 2, bias=False, stride=stride))
        self.add_module('bn', nn.BatchNorm2d(channels_out))
        self.add_module('act', activation)


class NonBottleneck1D(nn.Module):
    def __init__(self, inplanes, planes, activation=nn.ReLU(inplace=True)):
        super().__init__()
        self.conv3x1_1 = nn.Conv2d(inplanes, planes, (3, 1), padding=(1, 0), bias=True)
        self.conv1x3_1 = nn.Conv2d(planes, planes, (1, 3), padding=(0, 1), bias=True)
        self.bn1 = nn.BatchNorm2d(planes, eps=1e-03)
        self.act = activation
        self.conv3x1_2 = nn.Conv2d(planes, planes, (3, 1), padding=(1, 0), bias=True)
        self.conv1x3_2 = nn.Conv2d(planes, planes, (1, 3), padding=(0, 1), bias=True)
        self.bn2 = nn.BatchNorm2d(planes, eps=1e-03)

    def forward(self, x):
        out = self.act(self.conv3x1_1(x))
        out = self.act(self.bn1(self.conv1x3_1(out)))
        out = self.act(self.conv3x1_2(out))
        out = self.bn2(self.conv1x3_2(out))
        return self.act(out + x)


class Upsample(nn.Module):
    def forward(self, x):
        size = (int(x.shape[2] * 2), int(x.shape[3] * 2))
        return F.interpolate(x, size, mode='bilinear', align_corners=False)


class DecoderModule(nn.Module):
    def __init__(self, channels_in, channels_dec, activation=nn.ReLU(inplace=True),
                 nr_decoder_blocks=1, num_classes=4):
        super().__init__()
        self.conv3x3 = ConvBNAct(channels_in, channels_dec, kernel_size=3, activation=activation)
        self.decoder_blocks = nn.Sequential(
            *[NonBottleneck1D(channels_dec, channels_dec, activation=activation) for _ in range(nr_decoder_blocks)]
        )
        self.upsample = Upsample()
        self.side_output = nn.Conv2d(channels_dec, num_classes, kernel_size=1)

    def forward(self, decoder_features, encoder_features):
        out = self.conv3x3(decoder_features)
        out = self.decoder_blocks(out)
        out_side = self.side_output(out)
        out = self.upsample(out) + encoder_features
        return out, out_side
