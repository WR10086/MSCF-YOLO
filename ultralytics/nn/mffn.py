import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv


class MFFN(nn.Module):
    """
    Multi-feature Fusion Network (MFFN).

    Cross-layer fusion module placed in the neck. It complements shallow detail
    features (Fs) and deep semantic features (Fd) through two sub-modules:

      - ICM (Information Complementary Module): a channel gate learned from the
        concatenated joint feature reweights the *opposite* branch, producing
        complementary enhanced features Fes and Fed.
      - ISM (Information Screening Module): a parallel hybrid attention
        (channel + spatial) screens redundant responses and fuses the two
        streams with an adaptive weight w.

    Formula (Sec. 3.2 of the paper):
        Fc  = C(Fs, Fd)
        g   = sigmoid(Conv2(GAP(Fc)))
        Fes = Fs + Fd * g
        Fed = Fd + Fs * g
        Fec = C(Fed, Fes)
        wc  = MLP(GAP(Reduce(Fec)))     # channel attention
        ws  = Conv(Reduce(Fec))          # spatial attention
        w   = sigmoid(wc + ws)
        Ff  = w * Fes + (1 - w) * Fed

    Args:
        c1 (int): channels of each input stream (Fs and Fd share the same width).
        c2 (int, optional): output channels. Defaults to ``c1``.
        r (int): channel reduction ratio inside the attention branches.
    """

    def __init__(self, c1, c2=None, r=4):
        super().__init__()
        c2 = c2 or c1
        inter = max(c1 // r, 8)

        # ---- ICM: channel complementary gate ----
        self.icm_pool = nn.AdaptiveAvgPool2d(1)
        self.icm_fc = nn.Sequential(
            Conv(2 * c1, inter, 1, act=nn.ReLU()),
            Conv(inter, c1, 1, act=nn.Sigmoid()),
        )

        # ---- ISM: dimensionality reduction ----
        self.reduce = Conv(2 * c1, c1, 1, act=nn.ReLU())

        # channel attention branch (MLP on global pooled feature)
        self.ism_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_mlp = nn.Sequential(
            Conv(c1, inter, 1, act=nn.ReLU()),
            Conv(inter, c1, 1, act=False),
        )

        # spatial attention branch (7x7 conv -> single spatial map)
        self.spatial = Conv(c1, 1, 7, act=False)

        # output projection (in case c2 != c1)
        self.proj = Conv(c1, c2, 1, act=False) if c2 != c1 else nn.Identity()

    def forward(self, data):
        Fs, Fd = data  # shallow detail stream, deep semantic stream

        # ===== ICM: information complement =====
        Fc = torch.cat([Fs, Fd], dim=1)
        g = self.icm_fc(self.icm_pool(Fc))          # (B, C, 1, 1) channel gate
        Fes = Fs + Fd * g                            # enhanced shallow
        Fed = Fd + Fs * g                            # enhanced deep

        # ===== ISM: information screening =====
        Fec = torch.cat([Fed, Fes], dim=1)
        F = self.reduce(Fec)

        wc = self.channel_mlp(self.ism_pool(F))      # (B, C, 1, 1)
        ws = self.spatial(F)                         # (B, 1, H, W)
        w = torch.sigmoid(wc + ws)                   # unified fusion weight

        Ff = w * Fes + (1 - w) * Fed
        return self.proj(Ff)
