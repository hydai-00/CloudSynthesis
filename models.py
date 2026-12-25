import copy

import segmentation_models_pytorch as smp
import torch
from mamba_ssm import Mamba
from torch import nn
from torch.nn import functional as F

_TRAIN_RES = 256.0


class Detector(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = smp.Unet(
            encoder_name="mobilenet_v2",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=4,
        )

    def features(self, image):
        return self.backbone.decoder(self.backbone.encoder(image))

    def forward(self, image):
        return self.backbone.segmentation_head(self.features(image))


class Discriminator(Detector):
    def __init__(self, teacher):
        super().__init__()
        self.load_state_dict(teacher.state_dict())
        self.generated = copy.deepcopy(self.backbone.segmentation_head)

    def forward(self, image):
        features = self.features(image)
        return self.backbone.segmentation_head(features), self.generated(features)


class LayoutGenerator(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.backbone = smp.Unet(
            encoder_name="efficientnet-b2",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=4,
            classes=3,
        )

    def forward(self, cover, share, points=None, size=312):
        b = len(cover)
        targets = torch.stack([cover, cover * share], dim=1)
        planes = targets[:, :, None, None].expand(b, 2, size, size)
        noise = torch.randn(b, 1, size, size, device=cover.device)
        guide = cover.new_zeros((b, 1, 256, 256))
        if points is not None:
            batch, index = (points[..., 0] >= 0).nonzero(as_tuple=True)
            x, y = (points[batch, index] * 255).round().long().unbind(-1)
            guide[batch, 0, y, x] = 1
        guide = F.pad(guide, [(size - 256) // 2] * 4)
        inputs = torch.cat([planes, noise, guide], dim=1)
        features = self.backbone.encoder(inputs)
        return self.backbone.segmentation_head(self.backbone.decoder(features))

    @torch.no_grad()
    def sample(self, cover, share, points=None, shift=None):
        logits = self(cover, share, points)
        b, _, h, w = logits.shape
        labels = logits.argmax(1, keepdim=True)
        thick, thin = (labels == 1).float(), (labels == 2).float()
        if shift is None:
            dx = (torch.rand(b, device=cover.device) * 2 - 1) * 0.2
            dy = (torch.rand(b, device=cover.device) * 2 - 1) * 0.2
            shift = torch.stack([dx, dy], dim=1)
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=cover.device),
            torch.linspace(-1, 1, w, device=cover.device),
            indexing="ij",
        )
        grid = torch.stack([xx, yy], -1) - shift[:, None, None, :]
        shadow = F.grid_sample(thick, grid, align_corners=True) * (1 - thick) * (1 - thin)
        bg = 1 - (thick + thin + shadow).clamp(0, 1)
        return torch.cat([bg, thick, thin, shadow], 1)[:, :, 28:284, 28:284]


class LayoutDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = [3, 32, 64, 128, 256]
        for i, (cin, cout) in enumerate(zip(channels, channels[1:])):
            layers += [
                nn.Conv2d(cin, cout, 4, 2 if i < 3 else 1, 1),
                nn.LeakyReLU(0.2, inplace=True),
            ]
        self.model = nn.Sequential(*layers, nn.Conv2d(256, 1, 4, 1, 1))

    def forward(self, x):
        return self.model(x)


def _odd(k):
    k = int(round(float(k)))
    k = max(1, k)
    return k if k % 2 == 1 else k + 1


def lowpass(x, k):
    k = _odd(k)
    if k <= 1:
        return x
    p = k // 2
    return F.avg_pool2d(F.pad(x, (p, p, p, p), mode="reflect"), k, stride=1)


def core_q(mask, k=5, lo=0.35, hi=0.65, erode_px=0, size=None):
    t = (mask[:, 1:2] > 0.5).float()
    q = F.avg_pool2d(t, k, stride=1, padding=k // 2)
    q = ((q - lo) / (hi - lo)).clamp(0.0, 1.0)
    q = q * q * (3.0 - 2.0 * q)
    h = int(q.shape[-1]) if size is None else int(size)
    r = int(round(float(erode_px) * h / _TRAIN_RES))
    if r >= 1:
        q = -F.max_pool2d(-q, 2 * r + 1, stride=1, padding=r)
    return q


class VMambaBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.inner = dim
        self.n = 32
        assert self.inner % 2 == 0
        self.part = self.inner // 2
        self.in_proj = nn.Conv2d(dim, self.inner, 1)
        self.norm = nn.LayerNorm(self.part)
        self.mamba = Mamba(d_model=self.part, d_state=8, d_conv=3, expand=2)
        self.dir_embed = nn.Parameter(torch.zeros(2, 1, self.part))
        nn.init.normal_(self.dir_embed, std=0.02)
        self.dir_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(self.inner, 2, 1), nn.Softmax(dim=1)
        )
        self.fuse = nn.Conv2d(self.inner, self.inner, 1)
        self.out_proj = nn.Conv2d(self.inner, dim, 1)
        self.global_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // 4, 1),
            nn.GELU(),
            nn.Conv2d(dim // 4, dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        z = self.in_proj(x)
        if h > self.n or w > self.n:
            ph, pw = (self.n, self.n)
            z = F.adaptive_avg_pool2d(z, (ph, pw))
        else:
            ph, pw = (h, w)
        z0, z1 = z.chunk(2, 1)
        s0 = z0.flatten(2).transpose(1, 2)
        s1 = z1.transpose(2, 3).flatten(2).transpose(1, 2)
        seq = torch.cat([s0, s1], 0)
        n = seq.shape[1]
        dir_embed = (
            self.dir_embed.unsqueeze(1).expand(2, b, n, self.part).reshape(2 * b, n, self.part)
        )
        seq = self.mamba(self.norm(seq + dir_embed))
        y0, y1 = seq.chunk(2, 0)
        y0 = y0.transpose(1, 2).reshape(b, self.part, ph, pw)
        y1 = y1.transpose(1, 2).reshape(b, self.part, pw, ph).transpose(2, 3)
        weight = self.dir_gate(z).view(b, 2, 1, 1, 1)
        global_feat = (torch.stack([y0, y1], 1) * weight).reshape(b, self.inner, ph, pw)
        global_feat = self.fuse(global_feat)
        global_feat = self.out_proj(global_feat)
        if ph != h or pw != w:
            global_feat = F.interpolate(
                global_feat, size=(h, w), mode="bilinear", align_corners=False
            )
        return x + self.global_gate(global_feat) * global_feat


class MSConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        mid = out_channels
        self.reduce = nn.Sequential(
            nn.Conv2d(in_channels, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.GELU()
        )
        self.texture = nn.Sequential(
            nn.Conv2d(mid, mid, (1, 3), padding=(0, 1), groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, mid, (3, 1), padding=(1, 0), groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(mid, mid, 3, padding=1, groups=mid, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
        )
        self.expand = nn.Sequential(
            nn.Conv2d(mid, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels)
        )
        if in_channels == out_channels:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels)
            )
        self.act = nn.GELU()

    def forward(self, x):
        identity = self.shortcut(x)
        x = self.reduce(x)
        texture = self.texture(x)
        low = F.avg_pool2d(texture, 3, stride=1, padding=1)
        high = texture - low
        out = texture + high
        out = self.refine(out)
        out = self.expand(out)
        return self.act(out + identity)


class LGTBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.block = MSConv(cin, cout)
        self.mamba = VMambaBlock(cout)

    def forward(self, x):
        x = self.block(x)
        x = self.mamba(x)
        return x


class Down(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = LGTBlock(cin, cout)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        y = self.conv(x)
        return (y, self.pool(y))


class SPADE(nn.Module):
    def __init__(self, feat_ch, mask_ch, aff_lp=0.0, aff_lp_k=31, core_r=15):
        super().__init__()
        self.norm = nn.InstanceNorm2d(feat_ch, affine=False)
        self.shared = nn.Sequential(nn.Conv2d(mask_ch, 128, 3, 1, 1), nn.GELU())
        self.gamma = nn.Conv2d(128 + feat_ch, feat_ch, 3, 1, 1)
        self.beta = nn.Conv2d(128 + feat_ch, feat_ch, 3, 1, 1)
        self.aff_lp = float(aff_lp)
        self.aff_lp_k = int(aff_lp_k)
        self.core_r = int(core_r)

    def forward(self, feat, mask):
        mask = F.interpolate(mask, feat.shape[-2:], mode="nearest")
        h = self.shared(mask)
        if self.aff_lp > 0.0:
            q = core_q(mask, erode_px=self.core_r, size=feat.shape[-1])
            hp = feat - lowpass(feat, self.aff_lp_k * feat.shape[-1] / _TRAIN_RES)
            feat_aff = feat - self.aff_lp * q * hp
        else:
            feat_aff = feat
        h = torch.concat([feat_aff, h], dim=1)
        gamma = self.gamma(h)
        beta = self.beta(h)
        feat = self.norm(feat)
        return feat * (1 + gamma) + beta


class MambaBottleneck(nn.Module):
    def __init__(self, dim, depth=6):
        super().__init__()
        self.blocks = nn.Sequential(*[VMambaBlock(dim) for _ in range(depth)])

    def forward(self, x):
        return self.blocks(x)


class SurfaceStream(nn.Module):
    def __init__(self, img_ch=3, mask_ch=4, ch=32):
        super().__init__()
        c1, c2, c3 = (ch, ch * 2, ch * 3)
        self.enc0 = nn.Sequential(
            nn.Conv2d(img_ch + mask_ch, c1, 3, 1, 1), nn.BatchNorm2d(c1), nn.GELU()
        )
        self.enc1 = nn.Sequential(nn.Conv2d(c1, c2, 4, 2, 1), nn.BatchNorm2d(c2), nn.GELU())
        self.enc2 = nn.Sequential(nn.Conv2d(c2, c3, 4, 2, 1), nn.BatchNorm2d(c3), nn.GELU())
        self.blk = nn.Sequential(
            nn.Conv2d(c3, c3, 3, 1, 1),
            nn.BatchNorm2d(c3),
            nn.GELU(),
            nn.Conv2d(c3, c3, 3, 1, 1),
            nn.BatchNorm2d(c3),
            nn.GELU(),
        )
        self.dec1 = nn.Sequential(nn.Conv2d(c3 + c2, c2, 3, 1, 1), nn.BatchNorm2d(c2), nn.GELU())
        self.dec0 = nn.Sequential(nn.Conv2d(c2 + c1, ch, 3, 1, 1), nn.BatchNorm2d(ch), nn.GELU())

    def forward(self, ground, mask):
        x = torch.cat([ground, mask], dim=1)
        s0 = self.enc0(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        y = self.blk(s2)
        y = F.interpolate(y, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        y = self.dec1(torch.cat([y, s1], dim=1))
        y = F.interpolate(y, size=s0.shape[-2:], mode="bilinear", align_corners=False)
        return self.dec0(torch.cat([y, s0], dim=1))


class Up(nn.Module):
    def __init__(self, cin, skip_ch):
        super().__init__()
        self.conv = LGTBlock(cin + skip_ch, skip_ch)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class CloudGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.downs = nn.ModuleList()
        self.guides = nn.ModuleList()
        channels = [32, 64, 128, 256]
        cin = 1
        for ch in channels:
            self.downs.append(Down(cin, ch))
            self.guides.append(SPADE(ch, 4, aff_lp=0.5, aff_lp_k=31, core_r=15))
            cin = ch
        self.mid = MambaBottleneck(cin, depth=4)
        self.ups = nn.ModuleList()
        for ch in reversed(channels[:-1]):
            self.ups.append(Up(cin, ch))
            cin = ch
        self.cloud_head = nn.Sequential(nn.Conv2d(32, 3, 1), nn.Tanh())
        self.alpha_head = nn.Sequential(nn.Conv2d(64, 1, 1), nn.Sigmoid())
        self.shadow_head = nn.Sequential(nn.Conv2d(64, 1, 1), nn.Sigmoid())
        self.surf = SurfaceStream(3, 4, 32)

    def forward(self, clear, layout, texture):
        x = texture
        skips = []
        for down, guide in zip(self.downs, self.guides):
            features, x = down(x)
            skips.append(guide(features, layout))
        x = self.mid(x)
        for up, skip in zip(self.ups, reversed(skips[:-1])):
            x = up(x, skip)
        clear = clear.clamp(-1, 1)
        joint = torch.cat([x, self.surf(clear, layout)], dim=1)
        alpha = self.alpha_head(joint)
        return (alpha * self.cloud_head(x) + (1 - alpha) * clear) * self.shadow_head(joint)


def load_model(model, path, key):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights[key])
    return model.cuda().eval()
