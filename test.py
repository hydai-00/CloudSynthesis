import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from data import Pairs, TextureBank, read_rgb
from models import CloudGenerator, Detector, LayoutGenerator, load_model
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm


def rgb8(image):
    return (image * 255).round().clamp(0, 255).byte()


def evaluate(root, renderer, teacher, bank, seed):
    from torchmetrics.image.fid import FrechetInceptionDistance

    fid = FrechetInceptionDistance(feature=2048, normalize=False).cuda()
    pairs = DataLoader(Pairs(root, augment=False), batch_size=4, num_workers=2)
    for i, (cloudy, clear, _) in enumerate(tqdm(pairs)):
        cloudy, clear = cloudy.cuda(), clear.cuda()
        labels = teacher(cloudy).argmax(1)
        layout = F.one_hot(labels, 4).permute(0, 3, 1, 2).float()
        bank.rng.manual_seed(seed + i)
        result = renderer(clear, layout, bank.sample(len(clear)))
        fid.update(rgb8(cloudy), real=True)
        fid.update(rgb8(result), real=False)
    print(f"FID {fid.compute().item():.4f}")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--clear", type=Path)
    mode.add_argument("--test-dir", type=Path)
    parser.add_argument("--run", type=Path, default=Path("runs/rgb"))
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--cover", type=float, default=0.5)
    parser.add_argument("--thick-share", type=float, default=0.5)
    parser.add_argument("--point", type=int, nargs=2, action="append", metavar=("X", "Y"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not (0 <= args.cover <= 1 and 0 <= args.thick_share <= 1):
        parser.error("Fractions must be in [0, 1]")
    if args.point and any(v < 0 or v > 255 for xy in args.point for v in xy):
        parser.error("Point coordinates must be in [0, 255]")
    renderer = load_model(CloudGenerator(), args.run / "renderer.pth", "generator_ema")
    bank = TextureBank(args.run / "textures.npz", args.seed)
    if args.test_dir:
        teacher = load_model(Detector(), args.run / "teacher.pth", "detector")
        evaluate(args.test_dir, renderer, teacher, bank, args.seed)
        return
    generator = load_model(LayoutGenerator(), args.run / "layout.pth", "generator")
    clear = read_rgb(args.clear)[None].cuda()
    cover = clear.new_tensor([args.cover])
    share = clear.new_tensor([args.thick_share])
    points = clear.new_tensor([args.point]) / 255 if args.point else None
    torch.manual_seed(args.seed)
    layout = generator.sample(cover, share, points)
    result = renderer(clear, layout, bank.sample(1))
    args.output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb8(result[0]).permute(1, 2, 0).cpu().numpy()).save(
        args.output / "cloudy.png"
    )
    Image.fromarray(layout[0].argmax(0).byte().cpu().numpy()).save(args.output / "mask.png")


if __name__ == "__main__":
    main()
