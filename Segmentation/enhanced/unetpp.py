import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class UNetPP(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, encoder_name="resnet34"):
        super(UNetPP, self).__init__()
        self.model = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_weights="imagenet",
            in_channels=in_channels,
            classes=out_channels,
        )

    def forward(self, x):
        # SMP returns (B, C, H, W)
        x = self.model(x)
        # We need to return (B, H, W, C) for acceptance check
        return x.permute(0, 2, 3, 1)
