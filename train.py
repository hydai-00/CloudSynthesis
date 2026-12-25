import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from data import BalancedClouds, CloudLabels, Pairs, TextureBank, prepare
from losses import discriminator_loss, layout_loss, renderer_loss, teacher_loss
from models import (
    CloudGenerator,
    Detector,
    Discriminator,
    LayoutDiscriminator,
    LayoutGenerator,
    load_model,
)
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm, trange


def save(path, **state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train_teacher(args):
    model = Detector(pretrained=True).cuda()
    optimizer = Adam(model.parameters(), lr=2e-4)
    train = DataLoader(CloudLabels(args.data), batch_size=64, shuffle=True, num_workers=4)
    val = DataLoader(CloudLabels(args.data, "val"), batch_size=64, num_workers=4)
    best = -1
    for epoch in range(args.epochs or 50):
        model.train()
        for image, target in tqdm(train, desc=f"Teacher {epoch + 1}"):
            optimizer.zero_grad(set_to_none=True)
            loss = teacher_loss(model(image.cuda()), target.cuda())
            loss.backward()
            optimizer.step()
        model.eval()
        correct = count = 0
        with torch.no_grad():
            for image, target in val:
                pred = model(image.cuda()).argmax(1)
                correct += (pred == target.cuda()).sum().item()
                count += target.numel()
        accuracy = correct / count
        print(f"Validation accuracy {accuracy:.4f}")
        if accuracy > best:
            best = accuracy
            save(args.run / "teacher.pth", detector=model.state_dict())


def sample_points(cover):
    upper = (10 * cover).long()
    count = (torch.rand_like(cover) * (upper + 1)).long()
    points = torch.rand(len(cover), 10, 2, device=cover.device)
    points[torch.arange(10, device=cover.device)[None] >= count[:, None]] = -1
    return points


def crops(logits):
    offsets = [(0, 0), (0, 56), (28, 28), (56, 0), (56, 56)]
    return torch.cat([logits[:, :, y : y + 256, x : x + 256] for y, x in offsets]).softmax(1)


def train_layout(args, teacher):
    dataset = BalancedClouds(args.data, args.run / "buckets.json")
    model = LayoutGenerator(pretrained=True).cuda()
    critic = LayoutDiscriminator().cuda()
    opt_g = Adam(model.parameters(), lr=2e-4, betas=(0.5, 0.999))
    opt_d = Adam(critic.parameters(), lr=2e-4, betas=(0.5, 0.999))
    axis = torch.arange(-2, 3, device="cuda")
    kernel = torch.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2) / 2)
    kernel = (kernel / kernel.sum()).repeat(3, 1, 1, 1)
    for step in trange(1, args.steps + 1, desc="Layout"):
        cover, share = torch.rand(2, 18)
        cloudy = dataset.sample(cover, share)
        real = teacher(cloudy)
        real = torch.cat([real[:, :1] + real[:, 3:], real[:, 1:3]], 1)
        real = F.conv2d(real, kernel, padding=2, groups=3).softmax(1)
        cover, share = cover.cuda(), share.cuda()
        points = [sample_points(cover) for _ in range(2)]
        views = [model(cover, share, p) for p in points]
        patches = [crops(v) for v in views]

        opt_d.zero_grad(set_to_none=True)
        d_real = F.relu(1 - critic(real)).mean()
        d_fake = sum(F.relu(1 + critic(p.detach())).mean() for p in patches) / 2
        ((d_real + d_fake) / 2).backward()
        opt_d.step()

        critic.requires_grad_(False)
        opt_g.zero_grad(set_to_none=True)
        loss = (
            layout_loss(views, points, cover, share) - sum(critic(p).mean() for p in patches) / 2
        )
        loss.backward()
        opt_g.step()
        critic.requires_grad_(True)
        if step % 1000 == 0 or step == args.steps:
            save(args.run / "layout.pth", generator=model.state_dict(), step=step)


@torch.no_grad()
def update_ema(ema, model):
    for name, value in model.state_dict().items():
        if value.is_floating_point():
            ema[name].mul_(0.9999).add_(value, alpha=0.0001)
        else:
            ema[name].copy_(value)


def train_renderer(args, teacher):
    pairs = DataLoader(Pairs(args.data), batch_size=8, shuffle=True, num_workers=4, drop_last=True)
    labels = DataLoader(
        CloudLabels(args.data), batch_size=8, shuffle=True, num_workers=4, drop_last=True
    )
    if not len(pairs) or not len(labels):
        raise ValueError("At least eight examples are required in each training set")
    bank = TextureBank(args.run / "textures.npz", args.seed * 7919 + 17)
    layout = load_model(LayoutGenerator(), args.run / "layout.pth", "generator").requires_grad_(
        False
    )
    layout.train()
    model = CloudGenerator().cuda()
    ema = {k: v.clone() for k, v in model.state_dict().items()}
    critic = Discriminator(teacher).cuda()
    opt_g = Adam(model.parameters(), lr=1e-4, betas=(0.5, 0.999))
    opt_d = Adam(critic.parameters(), lr=2e-4, betas=(0.5, 0.999))
    step = 0
    iterator = iter(pairs)
    for epoch in range(args.epochs or 120):
        for image, label in tqdm(labels, desc=f"Renderer {epoch + 1}"):
            try:
                cloudy, clear, indices = next(iterator)
            except StopIteration:
                iterator = iter(pairs)
                cloudy, clear, indices = next(iterator)
            cloudy, clear = cloudy.cuda(), clear.cuda()
            batch = len(clear)
            reference = teacher(cloudy).argmax(1)
            observed = F.one_hot(reference, 4).permute(0, 3, 1, 2).float()
            texture = bank.sample(batch, indices)
            cover, share = torch.rand(2, batch).cuda()
            sampled = layout.sample(cover, share)
            request = sampled.argmax(1)

            critic.requires_grad_(False)
            opt_g.zero_grad(set_to_none=True)
            generated = model(clear, sampled, texture)
            g_loss = renderer_loss(clear, generated, request, critic, teacher)
            paired = model(clear, observed, texture)
            g_loss += renderer_loss(clear, paired, reference, critic, teacher)
            g_loss.backward()
            opt_g.step()
            update_ema(ema, model)

            if step % 2 == 0:
                critic.requires_grad_(True)
                critic.backbone.encoder.requires_grad_(False)
                opt_d.zero_grad(set_to_none=True)
                d_loss = discriminator_loss(critic(image.cuda()), label.cuda(), False)
                d_loss += discriminator_loss(critic(generated.detach()), request, True)
                d_loss += discriminator_loss(critic(paired.detach()), reference, True)
                d_loss += discriminator_loss(critic(cloudy), reference, False)
                (d_loss / 4).backward()
                opt_d.step()
            step += 1
        save(args.run / "renderer.pth", generator_ema=ema, epoch=epoch, global_step=step)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["teacher", "prepare", "layout", "renderer"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, default=Path("runs/rgb"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.run.mkdir(exist_ok=True, parents=True)
    if args.stage == "teacher":
        train_teacher(args)
        return
    teacher = load_model(Detector(), args.run / "teacher.pth", "detector").requires_grad_(False)
    if args.stage == "prepare":
        prepare(args.data, args.run, teacher)
    elif args.stage == "layout":
        train_layout(args, teacher)
    else:
        train_renderer(args, teacher)


if __name__ == "__main__":
    main()
