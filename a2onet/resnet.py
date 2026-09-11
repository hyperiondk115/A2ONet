import torch
import torch.nn as nn
from torch.hub import load_state_dict_from_url

RESNET34_URL = 'https://download.pytorch.org/models/resnet34-333f7ec4.pth'


def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, inplanes, planes, stride=1, downsample=None, activation=nn.ReLU(inplace=True)):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.act = activation
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class ResNet(nn.Module):
    def __init__(self, layers, input_channels=3, activation=nn.ReLU(inplace=True)):
        super().__init__()
        self.inplanes = 64
        self.act = activation
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.down_4_channels_out = 64
        self.down_8_channels_out = 128
        self.down_16_channels_out = 256
        self.down_32_channels_out = 512

        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1], stride=2)
        self.layer3 = self._make_layer(256, layers[2], stride=2)
        self.layer4 = self._make_layer(512, layers[3], stride=2)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(conv1x1(self.inplanes, planes, stride), nn.BatchNorm2d(planes))
        layers = [BasicBlock(self.inplanes, planes, stride, downsample, activation=self.act)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes, activation=self.act))
        return nn.Sequential(*layers)

    def forward_first_conv(self, x):
        return self.act(self.bn1(self.conv1(x)))

    def forward_layer1(self, x):
        return self.layer1(x)

    def forward_layer2(self, x):
        return self.layer2(x)

    def forward_layer3(self, x):
        return self.layer3(x)

    def forward_layer4(self, x):
        return self.layer4(x)

    def forward(self, x):
        x = self.maxpool(self.forward_first_conv(x))
        x1 = self.forward_layer1(x)
        x2 = self.forward_layer2(x1)
        x3 = self.forward_layer3(x2)
        x4 = self.forward_layer4(x3)
        return [x4, x3, x2, x1]


def resnet34(pretrained=True, weights_dir='path', **kwargs):
    model = ResNet([3, 4, 6, 3], **kwargs)
    if pretrained:
        weights = load_state_dict_from_url(RESNET34_URL, model_dir=weights_dir)
        weights.pop('fc.weight')
        weights.pop('fc.bias')
        model.load_state_dict(weights, strict=True)
    return model
