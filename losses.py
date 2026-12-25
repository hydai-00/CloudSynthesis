import torch
import torch.nn.functional as F


def teacher_loss(logits, labels):
    ce = F.cross_entropy(logits, labels, reduction="none")
    weights = logits.new_tensor([0.2, 1, 4, 4])
    focal = (weights[labels] * (1 - torch.exp(-ce)).square() * ce).mean()
    pred = logits.softmax(1)
    target = F.one_hot(labels, 4).permute(0, 3, 1, 2).float()
    intersection = (pred * target).sum((2, 3))
    total = (pred + target).sum((2, 3))
    dice = (2 * intersection + 1e-6) / (total + 1e-6)
    return focal + 1 - dice.mean()


def point_loss(prob, points):
    batch, index = (points[..., 0] >= 0).nonzero(as_tuple=True)
    if not len(batch):
        return prob.new_zeros(())
    x, y = (points[batch, index] * 255).unbind(1)
    axis = torch.arange(256, device=prob.device)
    dx = (axis[None] - x[:, None]).square()
    dy = (axis[None] - y[:, None]).square()
    weights = torch.exp(-(dy[:, :, None] + dx[:, None, :]) / (2 * 8**2))
    cloud = prob[batch, 1:3].sum(1)
    return ((weights * (1 - cloud).clamp_min(0)).sum((1, 2)) / weights.sum((1, 2))).mean()


def layout_loss(logits, points, cover, share):
    target = torch.stack([cover * share, cover * (1 - share)], 1)
    loss = 0
    for view, guide in zip(logits, points):
        center = view[:, :, 28:284, 28:284]
        area = (center / 0.2).softmax(1)[:, 1:3].mean((2, 3))
        ratio = (area - target).abs().sum(1).mean()
        prob = view.softmax(1)
        tv = prob.diff(dim=2).abs().mean() + prob.diff(dim=3).abs().mean()
        loss += 5 * ratio + point_loss(center.softmax(1), guide) + 0.1 * tv
    a, b = [v.softmax(1) for v in logits]
    distances = [(a - torch.rot90(b, k, (2, 3))).abs().mean() for k in range(4)]
    return loss / 2 - torch.stack(distances).min()


def discriminator_loss(outputs, labels, generated):
    real, fake = outputs
    semantic = F.cross_entropy(real + fake, labels)
    joint = F.cross_entropy(torch.cat([real, fake], dim=1), labels + 4 * int(generated))
    return semantic + 2 * joint


def renderer_loss(clear, image, labels, critic, teacher):
    real, fake = critic(image)
    joint = F.cross_entropy(torch.cat([real, fake], dim=1), labels)
    semantic = F.cross_entropy(teacher(image), labels)
    score = (fake.mean((1, 2, 3)) - real.mean((1, 2, 3))).mean()
    pred = (real + fake).argmax(1)
    cloud = ((pred == 1) | (pred == 2)).float()
    surface = 1 - cloud
    diff = (image - clear).abs().mean(1)
    stable = (surface * diff).sum() / (surface.sum() + 1e-8)
    change = (cloud * (1 - torch.exp(-diff))).sum() / (cloud.sum() + 1e-8)
    return joint + semantic + score + 10 * stable - change
