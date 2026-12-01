from pathlib import Path

import torch
from torch import nn


class DinoV3Wrapper(nn.Module):
    def __init__(self, root: str):
        super().__init__()
        root = Path(root).expanduser()
        checkpoint = (
            root / "checkpoints"
            / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
        )

        self.backbone = torch.hub.load(
            str(root / "upstream"),
            "dinov3_vitb16",
            source="local",
            pretrained=False,
        )
        self.backbone.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)
        )
        # 主干负责看图；训练时，相机投影层学习每张图是从哪个角度拍的。
        self.backbone.requires_grad_(False)
        self.camera_proj = nn.Linear(16, 768)

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

    def forward(self, images, cameras):
        # images: [B, V, 3, H, W]，取值范围 [0, 1]
        # cameras: [B, V, 16]
        self.backbone.eval()
        with torch.no_grad():
            pixels = (images.flatten(0, 1) - self.mean) / self.std
            features = self.backbone.forward_features(pixels)
            # 保留整张图的特征和各个小图块的特征，按原解码器需要的顺序排列。
            tokens = torch.cat(
                (
                    features["x_norm_clstoken"].unsqueeze(1),
                    features["x_norm_patchtokens"],
                ),
                dim=1,
            )

        camera_tokens = self.camera_proj(cameras.flatten(0, 1)).unsqueeze(1)
        return tokens + camera_tokens.to(tokens.dtype)
