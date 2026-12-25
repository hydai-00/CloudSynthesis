import csv
import json
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from tqdm import tqdm


def read_rgb(path, size=256):
    with Image.open(path) as image:
        image = image.convert("RGB")
        if size is not None and image.size != (size, size):
            image = TF.resize(image, [size, size])
        return TF.to_tensor(image)


def flips(image):
    if random.random() > 0.5:
        image = image.flip(-1)
    if random.random() > 0.5:
        image = image.flip(-2)
    return image


class CloudLabels(Dataset):
    def __init__(self, root, split="train"):
        self.root = root / "high" / split
        self.paths = sorted((self.root / "RGB").rglob("*.jpg"))
        if not self.paths:
            raise FileNotFoundError(self.root / "RGB")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        relative = path.relative_to(self.root / "RGB").with_suffix(".png")
        image = read_rgb(path, None)
        with Image.open(self.root / "label2" / relative) as mask:
            label = torch.from_numpy(np.array(mask, dtype=np.int64))
        h, w = label.shape
        y, x = random.randint(0, h - 256), random.randint(0, w - 256)
        return image[:, y : y + 256, x : x + 256], label[y : y + 256, x : x + 256]


class Pairs(Dataset):
    def __init__(self, root, augment=True):
        self.root = root
        self.files = sorted(
            p for p in (root / "cloudy_jpg").iterdir() if p.suffix.lower() in {".jpg", ".jpeg"}
        )
        self.augment = augment
        if not self.files:
            raise FileNotFoundError(root / "cloudy_jpg")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        pair = torch.stack([read_rgb(path), read_rgb(self.root / "cloud_free_jpg" / path.name)])
        if self.augment:
            pair = flips(pair)
        return pair[0], pair[1], index


def bucket(cover, share):
    return 10 * min(int(10 * cover), 9) + min(int(10 * share), 9)


class BalancedClouds:
    def __init__(self, root, path):
        self.root = root / "cloudy_jpg"
        self.groups = json.loads(path.read_text())
        self.keys = list(self.groups)

    def sample(self, cover, share):
        images = []
        for r, t in zip(cover.tolist(), share.tolist()):
            key = str(bucket(r, t))
            if key not in self.groups:
                key = random.choice(self.keys)
            images.append(flips(read_rgb(self.root / random.choice(self.groups[key]))))
        return torch.stack(images).cuda()


def texture_patch(prob, gray, residual):
    invalid = F.pad((prob < 0.7).float()[None, None], (15,) * 4, value=1)
    valid = 1 - F.max_pool2d(invalid, 31, stride=1)
    best = None
    for size in (192, 208, 224):
        score = F.avg_pool2d(valid, size, stride=1)
        if score.max() <= 1 - 1e-6:
            break
        y, x = divmod(int(score.flatten().argmax()), score.shape[-1])
        offset = (size - 192) // 2
        best = y + offset, x + offset
    if best is None:
        return None
    y, x = best
    patch = residual[y : y + 192, x : x + 192]
    if patch.square().mean().sqrt() < 0.004:
        return None
    if (gray[y : y + 192, x : x + 192] >= 0.99).float().mean() > 0.02:
        return None
    return patch.cpu().half().numpy()


@torch.no_grad()
def prepare(root, run, teacher):
    dataset = Pairs(root, augment=False)
    with (root / "splits_ori.csv").open(encoding="utf-8-sig", newline="") as file:
        regions = [r["roi"] for r in csv.DictReader(file) if int(r["split"]) == 1]
    if len(regions) != len(dataset):
        raise ValueError("Expected one split-1 region per training pair in filename order")
    _, region_ids = np.unique(regions, return_inverse=True)
    groups, counts = defaultdict(list), defaultdict(int)
    textures, owners = [], []
    for cloudy, _, indices in tqdm(DataLoader(dataset, batch_size=16, num_workers=4)):
        image = cloudy.cuda()
        probs = teacher(image).softmax(1)
        label = probs.argmax(1)
        thick = (label == 1).float().mean((1, 2))
        cover = thick + (label == 2).float().mean((1, 2))
        share = thick / cover.clamp_min(1e-8)
        gray = 0.2126 * image[:, :1] + 0.7152 * image[:, 1:2] + 0.0722 * image[:, 2:]
        residual = gray - F.avg_pool2d(F.pad(gray, (15,) * 4, mode="reflect"), 31, 1)
        for j, i in enumerate(indices.tolist()):
            groups[bucket(cover[j].item(), share[j].item())].append(dataset.files[i].name)
            region = int(region_ids[i])
            if i % 2 or counts[region] >= 64:
                continue
            patch = texture_patch(probs[j, 1], gray[j, 0], residual[j, 0])
            if patch is not None:
                textures.append(patch)
                owners.append(region)
                counts[region] += 1
    if not textures:
        raise RuntimeError("No valid thick-cloud patches found in the training split")
    (run / "buckets.json").write_text(json.dumps(groups))
    np.savez(run / "textures.npz", tex=np.stack(textures), roi_id=owners, file_roi=region_ids)


class TextureBank:
    def __init__(self, path, seed):
        with np.load(path, allow_pickle=False) as bank:
            self.patches = torch.from_numpy(bank["tex"])
            self.regions = bank["file_roi"]
            self.groups = {
                int(k): np.flatnonzero(bank["roi_id"] == k) for k in np.unique(bank["roi_id"])
            }
        self.rng = torch.Generator().manual_seed(seed)

    def draw(self, n):
        return int(torch.randint(n, (1,), generator=self.rng))

    def sample(self, batch, indices=None):
        excluded = set() if indices is None else set(self.regions[indices.cpu().numpy()])
        regions = [k for k in self.groups if k not in excluded] or list(self.groups)
        blocks = []
        for _ in range(batch):
            pool = self.groups[regions[self.draw(len(regions))]]
            patch = self.patches[pool[self.draw(len(pool))]].float()
            patch = torch.rot90(patch, self.draw(4), (0, 1))
            if self.draw(2):
                patch = patch.flip(1)
            if self.draw(2):
                patch = patch.flip(0)
            blocks.append(patch)
        z = F.interpolate(
            torch.stack(blocks)[:, None], (256, 256), mode="bilinear", align_corners=False
        )
        z -= z.mean((2, 3), keepdim=True)
        z /= z.square().mean((2, 3), keepdim=True).sqrt().clamp_min(1e-6)
        return 1.5 * z.cuda()
