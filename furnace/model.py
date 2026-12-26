"""The inspection model: a ResNet-18 that looks at a shadow and says how far off the wall is.

Written out here rather than imported from torchvision, because a torchvision build that matches
the Jetson's PyTorch is one more thing that can go wrong.
"""

import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, 1, 1, bias=False),
            nn.BatchNorm2d(outputs),
        )
        same = stride == 1 and inputs == outputs
        self.skip = (
            nn.Identity()
            if same
            else nn.Sequential(nn.Conv2d(inputs, outputs, 1, stride, bias=False), nn.BatchNorm2d(outputs))
        )

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class Inspector(nn.Module):
    """Takes uint8 pictures, returns the wall's height error in mm."""

    def __init__(self):
        super().__init__()
        layers = [nn.Conv2d(1, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True)]
        layers.append(nn.MaxPool2d(3, 2, 1))
        inputs = 64
        for outputs in (64, 128, 256, 512):
            layers.append(Block(inputs, outputs, stride=1 if outputs == 64 else 2))
            layers.append(Block(outputs, outputs, stride=1))
            inputs = outputs
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(512, 1)
        nn.init.zeros_(self.head.weight)  # so a model that knows nothing says "on target" for every wall
        nn.init.zeros_(self.head.bias)

    def forward(self, pictures):
        x = (pictures[:, None].float() / 255 - 0.3) / 0.25
        x = x.contiguous(memory_format=torch.channels_last)
        # The network itself works in cm. In dm, one step of the optimiser swung all answers by 4 cm at once, and
        # it learned more slowly: 16 mm off after a tenth of a run, instead of 4.
        return 10 * self.head(self.features(x).mean(dim=(2, 3))).squeeze(1)
