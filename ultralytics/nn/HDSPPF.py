import torch
import torch.nn as nn

from ultralytics.nn.modules.conv import Conv, DWConv


class HDSPPF(nn.Module):
    """
    Hybrid Dilated Separable Spatial Pyramid Pooling Fast (HDSPPF).

    - Serial 5x5 max-pooling pyramid (A1-A4): RF 1x1, 5x5, 9x9, 13x13.
    - Direction-aware + dilated branches (B1-B4): 1x3 & 3x1 depthwise separable
      kernel decomposition, followed by a 3x3 dilated convolution with dilation
      1/2/3/4, giving RF 5x5, 11x11, 17x17, 23x23.
    - Set decomposed=False to replace the decomposition branch with a plain 3x3
      conv (standard conv + dilated conv ablation, Table 6 row 1).

    Args:
        c1 (int): input channels.
        c2 (int): output channels.
        k (int): max-pooling kernel size.
        dilations (tuple[int]): dilation rates of the dilated branch.
        decomposed (bool): use depthwise separable kernel decomposition (True)
            or a plain 3x3 convolution (False).
    """

    def __init__(self, c1, c2, k=5, dilations=(1, 2, 3, 4), decomposed=True):
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.pool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.dir = nn.ModuleList()
        self.dconv = nn.ModuleList()
        for d in dilations:
            if decomposed:
                # kernel decomposition: horizontal 1x3 -> vertical 3x1 (depthwise separable)
                self.dir.append(nn.Sequential(
                    DWConv(c_, c_, (1, 3)),
                    DWConv(c_, c_, (3, 1)),
                ))
            else:
                # standard convolution branch (ablation: standard conv + dilated conv)
                self.dir.append(Conv(c_, c_, 3))
            # 3x3 dilated convolution for multi-scale context modeling
            self.dconv.append(Conv(c_, c_, 3, d=d))
        # 4 SPP pyramid maps + 4 dilated/decomposed maps
        self.cv2 = Conv(c_ * (len(self.dir) + 4), c2, 1, 1)

    def forward(self, x):
        x = self.cv1(x)
        # SPP serial pooling pyramid (A1-A4)
        spp = [x]
        spp.extend(self.pool(spp[-1]) for _ in range(3))
        # dilated + decomposed branches (B1-B4)
        dil = [dconv(dir_(self.pool(x))) for dir_, dconv in zip(self.dir, self.dconv)]
        return self.cv2(torch.cat(spp + dil, 1))
