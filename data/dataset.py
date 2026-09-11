import glob
import json
import os
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
LINE_WIDTH = 35
LABEL_IDS = {'r': 1, 's': 2, 'l': 3}
XML_CONTOUR_IDS = {'Ridge': 1, 'Silhouette': 2, 'Ligament': 3}


def get_split(root):
    splits = {}
    for name in ('train', 'val', 'test'):
        image_dir = os.path.join(root, name, 'images')
        files = []
        if os.path.isdir(image_dir):
            files = [f for f in glob.glob(os.path.join(image_dir, '*')) if f.lower().endswith(IMAGE_EXTS)]
        splits[name] = sorted(files)
    return splits['train'], splits['val'], splits['test']


def _image_size(image_path):
    with Image.open(image_path) as im:
        w, h = im.size
    return h, w


def _label_paths(image_path):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    split_dir = os.path.dirname(os.path.dirname(image_path))
    return os.path.join(split_dir, 'labels', stem + '.json'), os.path.join(split_dir, 'xmls', stem + '.xml')


def _draw_polyline(canvas, points, color, thickness):
    for i in range(1, len(points)):
        pt1 = tuple(int(v) for v in points[i - 1])
        pt2 = tuple(int(v) for v in points[i])
        cv2.line(canvas, pt1, pt2, color, thickness)


def render_json(json_path, image_path, width=LINE_WIDTH):
    with open(json_path, 'r') as f:
        data = json.load(f)
    h, w = data.get('imageHeight'), data.get('imageWidth')
    if h is None or w is None:
        h, w = _image_size(image_path)
    canvas = np.zeros((int(h), int(w)), dtype=np.uint8)
    thickness = int(width * canvas.shape[0] / 1080)
    for shape in data['shapes']:
        color = LABEL_IDS.get(shape['label'][:1].lower(), 0)
        _draw_polyline(canvas, shape['points'], color, thickness)
    return canvas


def render_xml(xml_path, image_path, width=LINE_WIDTH):
    h, w = _image_size(image_path)
    canvas = np.zeros((h, w), dtype=np.uint8)
    thickness = int(width * h / 1080)
    root = ET.parse(xml_path).getroot()
    for contour in root.findall('contour'):
        color = XML_CONTOUR_IDS.get(contour.find('contourType').text, 3)
        xs = [float(v) for v in contour.find('imagePoints/x').text.split(',')]
        ys = [float(v) for v in contour.find('imagePoints/y').text.split(',')]
        _draw_polyline(canvas, list(zip(xs, ys)), color, thickness)
    return canvas


def load_label(image_path):
    json_path, xml_path = _label_paths(image_path)
    if os.path.exists(json_path):
        return render_json(json_path, image_path)
    if os.path.exists(xml_path):
        return render_xml(xml_path, image_path)
    raise FileNotFoundError(f'no label for {image_path}: tried {json_path} and {xml_path}')


def load_image(image_path, size):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (size, size))
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_mask(image_path, size, num_classes=4):
    label = load_label(image_path)
    label = cv2.resize(label, (size, size), interpolation=cv2.INTER_NEAREST)
    return np.stack([(label == c) for c in range(num_classes)], axis=0).astype(np.float32)


class LandmarkDataset(Dataset):
    def __init__(self, file_names, img_size=1024, num_classes=4):
        self.file_names = list(file_names)
        self.img_size = img_size
        self.num_classes = num_classes

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        path = self.file_names[idx]
        image = load_image(path, self.img_size)
        mask = load_mask(path, self.img_size, self.num_classes)
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        mask = torch.from_numpy(mask)
        return image, mask, path
