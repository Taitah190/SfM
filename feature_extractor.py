import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np

class SimpleEncoder(nn.Module):
    def __init__(self, out_channels=64):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1)   # H,W -> H/2,W/2
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # H/2,W/2 -> H/4,W/4
        self.conv3 = nn.Conv2d(64, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        return x   # shape: (B, 64, H/4, W/4)


def build_encoder(device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleEncoder(out_channels=64).to(device)
    model.eval()
    return model, device