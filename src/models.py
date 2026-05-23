# src/models.py

import torch.nn as nn


class CNNModel(nn.Module):

    def __init__(self):

        super().__init__()

        # ==================================================
        # FEATURE EXTRACTOR
        # ==================================================

        self.features = nn.Sequential(

            # ------------------------------------------
            # BLOCK 1
            # ------------------------------------------

            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            # ------------------------------------------
            # BLOCK 2
            # ------------------------------------------

            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            # ------------------------------------------
            # BLOCK 3
            # ------------------------------------------

            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2)
        )

        # ==================================================
        # CLASSIFIER
        # ==================================================

        self.classifier = nn.Sequential(

            nn.AdaptiveAvgPool2d((4, 4)),

            nn.Flatten(),

            nn.Linear(128 * 4 * 4, 256),

            nn.ReLU(),

            nn.Linear(256, 43)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x