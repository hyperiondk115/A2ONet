import torch
import torch.nn as nn
import torch.nn.functional as F

from segment_anything import sam_model_registry
from depth_anything_v2.dpt import DepthAnythingV2

from .ifc import IFCBlock
from .fosf import FOSF
from .asco import BezierProposer, CurveToMaskFusion, CurveRefineBlock
from .decoder import ConvBNAct, DecoderModule, Upsample
from .resnet import resnet34

DEPTH_ANYTHING_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}


class ASCODecoder(nn.Module):
    def __init__(self, channels_in, channels_decoder, activation=nn.ReLU(inplace=True),
                 nr_decoder_blocks=(3, 3, 3), num_classes=4, num_curve_classes=3, K=20, N=24):
        super().__init__()
        self.curve_proposer_1 = BezierProposer(channels_in, num_classes=num_curve_classes, K=K, N=N)
        self.curve_mask_fusion_1 = CurveToMaskFusion(channels_in, num_classes=num_curve_classes)

        self.decoder_module_1 = DecoderModule(channels_in, channels_decoder[0], activation, nr_decoder_blocks[0], num_classes)
        self.decoder_module_2 = DecoderModule(channels_decoder[0], channels_decoder[1], activation, nr_decoder_blocks[1], num_classes)
        self.decoder_module_3 = DecoderModule(channels_decoder[1], channels_decoder[2], activation, nr_decoder_blocks[2], num_classes)

        self.conv_out = nn.Conv2d(channels_decoder[2], num_classes, kernel_size=3, padding=1)
        self.upsample1 = Upsample()
        self.upsample2 = Upsample()

        self.curve_refine_2 = CurveRefineBlock(channels_decoder[0], num_classes=num_curve_classes)
        self.curve_mask_fusion_2 = CurveToMaskFusion(channels_decoder[1], num_classes=num_curve_classes)
        self.curve_refine_3 = CurveRefineBlock(channels_decoder[1], num_classes=num_curve_classes)
        self.curve_mask_fusion_3 = CurveToMaskFusion(channels_decoder[2], num_classes=num_curve_classes)
        self.curve_refine_4 = CurveRefineBlock(channels_decoder[2], num_classes=num_curve_classes)
        self.curve_mask_fusion_4 = CurveToMaskFusion(channels_decoder[2], num_classes=num_curve_classes)

    def set_fusion_alpha(self, alpha):
        for m in (self.curve_mask_fusion_1, self.curve_mask_fusion_2, self.curve_mask_fusion_3, self.curve_mask_fusion_4):
            m.set_alpha(alpha)

    def forward(self, enc_outs):
        enc_out, skip_16, skip_8, skip_4 = enc_outs

        curve_1 = self.curve_proposer_1(enc_out)
        enc_out_fused, curve_map_1 = self.curve_mask_fusion_1(enc_out, curve_1["ctrl_pts"])
        out_1, _ = self.decoder_module_1(enc_out_fused, skip_16)

        ctrl_2, scores_2 = self.curve_refine_2(curve_1["ctrl_pts"], curve_1["scores"], out_1)
        out_1_fused, curve_map_2 = self.curve_mask_fusion_2(out_1, ctrl_2)
        out_2, _ = self.decoder_module_2(out_1_fused, skip_8)

        ctrl_3, scores_3 = self.curve_refine_3(ctrl_2, scores_2, out_2)
        out_2_fused, curve_map_3 = self.curve_mask_fusion_3(out_2, ctrl_3)
        out_3, _ = self.decoder_module_3(out_2_fused, skip_4)

        ctrl_4, scores_4 = self.curve_refine_4(ctrl_3, scores_3, out_3)
        out_3_fused, curve_map_4 = self.curve_mask_fusion_4(out_3, ctrl_4)

        out = self.upsample2(self.upsample1(self.conv_out(out_3_fused)))

        return {
            'mask_out': out,
            'curve_output_1': curve_1,
            'curve_output_2': {"ctrl_pts": ctrl_2, "scores": scores_2},
            'curve_output_3': {"ctrl_pts": ctrl_3, "scores": scores_3},
            'curve_output_4': {"ctrl_pts": ctrl_4, "scores": scores_4},
            'curve_map_1': curve_map_1,
            'curve_map_2': curve_map_2,
            'curve_map_3': curve_map_3,
            'curve_map_4': curve_map_4,
        }


class A2ONet(nn.Module):
    def __init__(self, num_classes=4, channels_decoder=(128, 128, 128), nr_decoder_blocks=(3, 3, 3),
                 num_curve_classes=3, K=20, N=24, depth_encoder='vitb',
                 sam_checkpoint='path/sam_vit_b_01ec64.pth',
                 depth_checkpoint='path/depth_anything_v2_vitb.pth',
                 pretrained_dir='path', pretrained_resnet=True):
        super().__init__()
        self.activation = nn.ReLU(inplace=True)

        sam = sam_model_registry["vit_b"](checkpoint=sam_checkpoint)
        self.sam_encoder = sam.image_encoder

        self.depth_encoder = DepthAnythingV2(**DEPTH_ANYTHING_CONFIGS[depth_encoder])
        self.depth_encoder.load_state_dict(torch.load(depth_checkpoint, map_location='cpu'))
        self.depth_encoder.eval()

        self.illum = IFCBlock(l_min=0.2, g_max=3.0, head_ch=32, down_stride=8)

        self.encoder = resnet34(pretrained=pretrained_resnet, weights_dir=pretrained_dir, activation=self.activation)

        self.skip_layer1 = self._make_skip(self.encoder.down_4_channels_out, channels_decoder[2])
        self.skip_layer2 = self._make_skip(self.encoder.down_8_channels_out, channels_decoder[1])
        self.skip_layer3 = self._make_skip(self.encoder.down_16_channels_out, channels_decoder[0])

        self.skip_wgt_fused = FOSF(channels_decoder[0], channels_decoder[0])
        self.skip_wgt_3 = FOSF(channels_decoder[0], channels_decoder[0])
        self.skip_wgt_2 = FOSF(channels_decoder[1], channels_decoder[1])
        self.skip_wgt_1 = FOSF(channels_decoder[2], channels_decoder[2])

        self.fusion_conv = nn.Sequential(
            nn.Conv2d(256 + 512, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(32, 512),
            self.activation,
            nn.Conv2d(512, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(32, 256),
            self.activation,
            nn.Conv2d(256, channels_decoder[0], kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(16, channels_decoder[0]),
            self.activation,
        )

        self.decoder = ASCODecoder(
            channels_in=channels_decoder[0],
            channels_decoder=channels_decoder,
            activation=self.activation,
            nr_decoder_blocks=nr_decoder_blocks,
            num_classes=num_classes,
            num_curve_classes=num_curve_classes,
            K=K,
            N=N,
        )

    def _make_skip(self, channels_in, channels_out):
        if channels_in == channels_out:
            return nn.Sequential()
        return nn.Sequential(ConvBNAct(channels_in, channels_out, kernel_size=1, activation=self.activation))

    def set_fusion_alpha(self, alpha):
        self.decoder.set_fusion_alpha(alpha)

    def forward(self, image):
        depth_in = F.interpolate(image, size=(1022, 1022), mode='bilinear')
        depth = self.depth_encoder.infer_image(depth_in).expand(-1, 3, -1, -1)
        sam_features, _ = self.sam_encoder(depth)

        image_enh, illum_aux = self.illum(image)
        out = self.encoder.forward_first_conv(image_enh)
        out = F.max_pool2d(out, kernel_size=3, stride=2, padding=1)
        out1 = self.encoder.forward_layer1(out)
        out2 = self.encoder.forward_layer2(out1)
        out3 = self.encoder.forward_layer3(out2)
        out4 = self.encoder.forward_layer4(out3)

        sam_features = F.interpolate(sam_features, size=out4.shape[-2:], mode='bilinear')
        fused = self.fusion_conv(torch.cat([sam_features, out4], dim=1))

        enc_outs = [
            self.skip_wgt_fused(fused),
            self.skip_wgt_3(self.skip_layer3(out3)),
            self.skip_wgt_2(self.skip_layer2(out2)),
            self.skip_wgt_1(self.skip_layer1(out1)),
        ]
        outputs = self.decoder(enc_outs)
        outputs["illum_L"] = illum_aux["L"]
        outputs["illum_gain"] = illum_aux["gain"]
        outputs["illum_k"] = illum_aux["k"]
        return outputs
