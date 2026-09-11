# A2ONet

Official implementation of **Attenuation-Resilient Alternating Optimization for Laparoscopic Liver Landmark Detection**.

A2ONet detects three anatomical landmarks (ridge, silhouette, falciform ligament) in laparoscopic liver images and consists of:

- **IFC** (`a2onet/ifc.py`): illumination field correction that estimates a low-frequency illumination field and re-gains the RGB input.
- **FOSF** (`a2onet/fosf.py`): frequency-oriented skip fusion (Haar DWT sub-band gating + multi-orientation Gabor gating + CBAM) applied to every skip connection and to the fused bottleneck feature.
- **ASCO** (`a2onet/asco.py`, `a2onet/model.py::ASCODecoder`): alternating segmentation/curve optimisation decoder with a Bézier proposer, curve-to-mask fusion and cascaded curve refinement over four stages.
- Encoders: ResNet-34 on the corrected RGB image and a frozen SAM ViT-B image encoder applied to the Depth Anything V2 depth prediction.

## Installation

```bash
conda create -n a2onet python=3.9 -y
conda activate a2onet
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Pretrained weights

Download and place the following files under `path/`:

| File | Source |
| --- | --- |
| `path/sam_vit_b_01ec64.pth` | [Segment Anything ViT-B](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) |
| `path/depth_anything_v2_vitb.pth` | [Depth Anything V2 ViT-B](https://huggingface.co/depth-anything/Depth-Anything-V2-Base) |

The ImageNet-pretrained ResNet-34 weights are downloaded automatically into `path/` on first run.

## Datasets

Three datasets are supported: **L3D**, **L3D-2K** and **P2ILF**. Each dataset root must contain `train/`, `test/` and optionally `val/` folders with the layout below. Labels are read from `labels/*.json` (LabelMe polylines, L3D and L3D-2K) or `xmls/*.xml` (P2ILF contour files); the loader picks whichever exists for each image.

```
datasets/
├── L3D/
│   ├── train/{images,labels}/
│   ├── val/{images,labels}/
│   └── test/{images,labels}/
├── L3D-2K/
│   ├── train/{images,labels}/
│   ├── val/{images,labels}/
│   └── test/{images,labels}/
└── P2ILF/
    ├── train/{images,xmls}/
    └── test/{images,xmls}/
```

Landmark polylines are rasterised onto a canvas of the original frame size (taken from the JSON `imageWidth`/`imageHeight` or the image header) with a line width of `35 * H / 1080` pixels, then resized to `1024 x 1024`. Label prefixes `r*`, `s*`, `l*` (JSON) and contour types `Ridge`, `Silhouette`, `Ligament` (XML) map to classes 1, 2, 3.

## Training

Multi-GPU training with `torchrun` (per-GPU batch size 1, global batch = number of GPUs):

```bash
GPUS=0,1,2,3,4 scripts/train_l3d.sh
GPUS=0,1,2,3,4 scripts/train_l3d2k.sh
GPUS=0,1,2,3,4 scripts/train_p2ilf.sh
```

Equivalent explicit command:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4 torchrun --standalone --nproc_per_node=5 train.py \
  --data_path datasets/L3D --save_dir experiments/L3D --epochs 100 --batch_size 1 --lr 1e-4
```

Single-GPU training:

```bash
CUDA_VISIBLE_DEVICES=0 python train.py --data_path datasets/L3D --save_dir experiments/L3D --batch_size 2
```

Outputs written to `--save_dir`: `train_log.txt`, `metrics.json` (per-evaluation val/test metrics), `best_path.pth` (best test Dice), `best_val_path.pth` (best val Dice, when a val split exists) and `last_checkpoint.pth`. Add `--save_vis` to dump predictions and Bézier curves for every test image at each evaluation.

## Evaluation

```bash
scripts/test.sh L3D experiments/L3D/best_path.pth
python test.py --data_path datasets/P2ILF --model_path experiments/P2ILF/best_path.pth --split test --save_vis
```

Reported metrics are the image-level mean of Dice, IoU and ASSD (pixels at `1024 x 1024`, 80 when either prediction or ground truth is empty), computed over the three foreground classes jointly.

## Project structure

```
A2ONet/
├── a2onet/
│   ├── model.py       A2ONet and ASCODecoder
│   ├── ifc.py         IFC block
│   ├── fosf.py        FOSF block
│   ├── asco.py        Bézier proposer, curve-to-mask fusion, curve refinement
│   ├── decoder.py     decoder building blocks
│   ├── resnet.py      ResNet-34 encoder
│   ├── losses.py      Dice + BCE, illumination regularisation, soft-clDice curve loss and curricula
│   └── metrics.py     Dice / IoU / ASSD
├── data/dataset.py    dataset splits and JSON / XML label rendering
├── segment_anything/  SAM image encoder
├── depth_anything_v2/ Depth Anything V2
├── train.py
├── test.py
├── visualize.py
└── scripts/
```

## Acknowledgements

This code builds upon [D2GPLand](https://github.com/PJLallen/D2GPLand), [ESANet](https://github.com/TUI-NICR/ESANet), [Segment Anything](https://github.com/facebookresearch/segment-anything) and [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2).
