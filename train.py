import argparse
import json
import logging
import os
import random

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from tqdm import tqdm

from a2onet import A2ONet, A2OCriterion
from a2onet.metrics import compute_metrics
from data.dataset import LandmarkDataset, get_split
from visualize import save_case


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed():
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://", device_id=torch.device("cuda", local_rank))
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def is_main_process():
    return (not dist.is_available()) or (not dist.is_initialized()) or dist.get_rank() == 0


def gather_lists(*lists):
    if not (dist.is_available() and dist.is_initialized()):
        return lists
    out = []
    for lst in lists:
        buf = [None] * dist.get_world_size()
        dist.all_gather_object(buf, lst)
        out.append([x for part in buf for x in part])
    return tuple(out)


def unwrap(model):
    return model.module if isinstance(model, DDP) else model


def setup_logger(save_dir, enabled=True):
    logger = logging.getLogger("a2onet")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    if not enabled:
        logger.addHandler(logging.NullHandler())
        return logger
    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%m-%d %H:%M:%S")
    fh = logging.FileHandler(os.path.join(save_dir, "train_log.txt"))
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def build_model(args, device):
    model = A2ONet(
        num_classes=args.num_classes,
        K=args.num_anchors,
        sam_checkpoint=args.sam_checkpoint,
        depth_checkpoint=args.depth_checkpoint,
        pretrained_dir=args.pretrained_dir,
    ).to(device)
    model.depth_encoder.requires_grad_(False)
    model.sam_encoder.requires_grad_(False)
    return model


@torch.no_grad()
def evaluate(model, loader, device, num_classes=4, vis_root=None, desc="eval"):
    model.eval()
    dices, ious, assds = [], [], []
    for image, mask, name in tqdm(loader, desc=desc, leave=False, disable=not is_main_process()):
        image = image.to(device)
        mask = mask.to(device)
        outputs = model(image)
        pred = torch.argmax(outputs['mask_out'], dim=1)[0].cpu().numpy()
        gt = torch.argmax(mask, dim=1)[0].cpu().numpy()
        dice, iou, dist_ = compute_metrics(pred, gt, num_classes)
        dices.append(dice)
        ious.append(iou)
        assds.append(dist_)
        if vis_root is not None:
            save_case(os.path.join(vis_root, os.path.splitext(os.path.basename(name[0]))[0]), image, pred, outputs)
    dices, ious, assds = gather_lists(dices, ious, assds)
    return float(np.mean(dices)), float(np.mean(ious)), float(np.mean(assds))


def make_eval_loader(files, args, rank=0, world_size=1):
    ds = LandmarkDataset(files[rank::world_size], img_size=args.img_size, num_classes=args.num_classes)
    return DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True)


def train(args):
    distributed, rank, world_size, local_rank = init_distributed()
    set_seed(args.seed)
    if is_main_process():
        os.makedirs(args.save_dir, exist_ok=True)
    if distributed:
        dist.barrier()
    log = setup_logger(args.save_dir, enabled=is_main_process())
    log.info("args: " + json.dumps(vars(args)))
    log.info(f"distributed={distributed} world_size={world_size} global batch={args.batch_size * world_size}")

    train_files, val_files, test_files = get_split(args.data_path)
    log.info(f"split sizes: train={len(train_files)} val={len(val_files)} test={len(test_files)}")

    train_dataset = LandmarkDataset(train_files, img_size=args.img_size, num_classes=args.num_classes)
    train_sampler = None
    if distributed:
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank,
                                           shuffle=True, seed=args.seed, drop_last=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=(train_sampler is None),
                              sampler=train_sampler, num_workers=args.num_workers, pin_memory=True, drop_last=True)
    val_loader = make_eval_loader(val_files, args, rank, world_size) if len(val_files) > 0 else None
    test_loader = make_eval_loader(test_files, args, rank, world_size)

    device = torch.device("cuda", local_rank) if distributed else torch.device(args.device)
    model = build_model(args, device)
    if distributed:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)

    criterion = A2OCriterion(args.epochs, lambda_illum=args.lambda_illum, w_curve_max=args.w_curve_max)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, args.min_lr)

    best = {"dice": -1.0, "iou": -1.0, "assd": -1.0}
    best_val_dice = -1.0
    history = []

    for epoch in range(args.epochs):
        alpha = criterion.fusion_alpha(epoch)
        unwrap(model).set_fusion_alpha(alpha)
        log.info(f"epoch [{epoch}/{args.epochs}] fusion alpha={alpha:.3f} lr={optimizer.param_groups[0]['lr']:.2e}")
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        model.train()
        sums = torch.zeros(4, device=device)
        n_iter = 0
        for image, mask, _ in tqdm(train_loader, disable=not is_main_process(), leave=False):
            image = image.to(device)
            mask = mask.to(device)
            outputs = model(image)
            loss, parts = criterion(outputs, mask, epoch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            sums += torch.stack([loss.detach(), parts['seg'], parts['curve'], parts['illum']])
            n_iter += 1

        sums = sums / max(n_iter, 1)
        if distributed:
            dist.all_reduce(sums, op=dist.ReduceOp.AVG)
        log.info('epoch [{}/{}] loss:{:.4f} seg:{:.4f} curve:{:.4f} illum:{:.4f}'.format(epoch, args.epochs, *sums.tolist()))

        is_last = epoch == args.epochs - 1
        if epoch % args.val_interval == 0 or is_last:
            if is_main_process():
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": unwrap(model).state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                }, os.path.join(args.save_dir, "last_checkpoint.pth"))

            vis_root = None
            if args.save_vis:
                vis_root = os.path.join(args.save_dir, "test_vis", f"epoch_{epoch:03d}")
                if is_main_process():
                    os.makedirs(vis_root, exist_ok=True)
                if distributed:
                    dist.barrier()

            if val_loader is not None:
                val_dice, val_iou, val_assd = evaluate(model, val_loader, device, args.num_classes, desc=f"val ep{epoch}")
                log.info('epoch [{}/{}] VAL  dice:{:.4f} iou:{:.4f} assd:{:.4f}'.format(epoch, args.epochs, val_dice, val_iou, val_assd))
            else:
                val_dice = val_iou = val_assd = float('nan')
            test_dice, test_iou, test_assd = evaluate(model, test_loader, device, args.num_classes, vis_root, desc=f"test ep{epoch}")
            log.info('epoch [{}/{}] TEST dice:{:.4f} iou:{:.4f} assd:{:.4f}'.format(epoch, args.epochs, test_dice, test_iou, test_assd))

            history.append({
                "epoch": epoch,
                "val": None if val_loader is None else {"dice": val_dice, "iou": val_iou, "assd": val_assd},
                "test": {"dice": test_dice, "iou": test_iou, "assd": test_assd},
            })
            if is_main_process():
                with open(os.path.join(args.save_dir, "metrics.json"), "w") as f:
                    json.dump(history, f, indent=2)

            if test_dice > best["dice"]:
                best = {"dice": test_dice, "iou": test_iou, "assd": test_assd}
                if is_main_process():
                    torch.save(unwrap(model).state_dict(), os.path.join(args.save_dir, "best_path.pth"))
            if val_loader is not None and val_dice > best_val_dice:
                best_val_dice = val_dice
                if is_main_process():
                    torch.save(unwrap(model).state_dict(), os.path.join(args.save_dir, "best_val_path.pth"))
                log.info('epoch [{}/{}] new best VAL dice -> test dice:{:.4f} iou:{:.4f} assd:{:.4f}'.format(
                    epoch, args.epochs, test_dice, test_iou, test_assd))

            log.info("best TEST dice:{:.4f} iou:{:.4f} assd:{:.4f} | best VAL dice:{:.4f}".format(
                best["dice"], best["iou"], best["assd"], best_val_dice))
            if distributed:
                dist.barrier()

        scheduler.step()

    if distributed:
        dist.destroy_process_group()
    return best


def parse_args():
    parser = argparse.ArgumentParser(description='A2ONet training')
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--save_dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--lambda_illum', type=float, default=0.01)
    parser.add_argument('--w_curve_max', type=float, default=0.2)
    parser.add_argument('--val_interval', type=int, default=5)
    parser.add_argument('--img_size', type=int, default=1024)
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--num_anchors', type=int, default=20)
    parser.add_argument('--sam_checkpoint', type=str, default='path/sam_vit_b_01ec64.pth')
    parser.add_argument('--depth_checkpoint', type=str, default='path/depth_anything_v2_vitb.pth')
    parser.add_argument('--pretrained_dir', type=str, default='path')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--save_vis', action='store_true')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    best = train(args)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(best, indent=2))
