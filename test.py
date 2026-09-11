import argparse
import json
import os

import torch

from a2onet import A2ONet
from data.dataset import get_split
from train import evaluate, make_eval_loader


def load_weights(model, path):
    state = torch.load(path, map_location='cpu')
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    model.load_state_dict(state, strict=True)
    return model


def parse_args():
    parser = argparse.ArgumentParser(description='A2ONet evaluation')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--split', type=str, default='test', choices=['train', 'val', 'test'])
    parser.add_argument('--out_dir', type=str, default=None)
    parser.add_argument('--img_size', type=int, default=1024)
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--num_anchors', type=int, default=20)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--sam_checkpoint', type=str, default='path/sam_vit_b_01ec64.pth')
    parser.add_argument('--depth_checkpoint', type=str, default='path/depth_anything_v2_vitb.pth')
    parser.add_argument('--pretrained_dir', type=str, default='path')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--save_vis', action='store_true')
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.model_path))
    os.makedirs(out_dir, exist_ok=True)

    train_files, val_files, test_files = get_split(args.data_path)
    files = {'train': train_files, 'val': val_files, 'test': test_files}[args.split]
    loader = make_eval_loader(files, args)

    model = A2ONet(
        num_classes=args.num_classes,
        K=args.num_anchors,
        sam_checkpoint=args.sam_checkpoint,
        depth_checkpoint=args.depth_checkpoint,
        pretrained_dir=args.pretrained_dir,
        pretrained_resnet=False,
    )
    load_weights(model, args.model_path).to(device)
    model.set_fusion_alpha(1.0)

    vis_root = os.path.join(out_dir, f'{args.split}_vis') if args.save_vis else None
    dice, iou, assd = evaluate(model, loader, device, args.num_classes, vis_root, desc=args.split)
    result = {'split': args.split, 'num_images': len(files), 'dice': dice, 'iou': iou, 'assd': assd}
    print(json.dumps(result, indent=2))
    with open(os.path.join(out_dir, f'{args.split}_metrics.json'), 'w') as f:
        json.dump(result, f, indent=2)


if __name__ == '__main__':
    main()
