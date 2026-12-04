# -*- coding: utf-8 -*-
"""networks of LaueNN-GPU: input (B, n_bins) histograms of angular distances, output (B, n_classes) logits"""
import torch
from torch import nn
import torch.nn.functional as F


def lauenn_hidden_sizes(n_bins: int, n_outputs: int):
    """hidden layer sizes of lauetoolsnn.NNmodels.model_arch_general (LaueNN 2022)"""
    if n_outputs >= n_bins:
        param = n_bins
        if param * 15 < 2 * n_outputs:
            param = (n_bins + n_outputs) // 2
    else:
        param = n_outputs
    return n_bins, (param * 15 + n_bins) // 2, param * 15


class LaueNNDense(nn.Module):
    """LaueNN dense network: 3 hidden layers (sizes of model_arch_general), ReLU, dropout 0.3"""

    def __init__(self, n_bins: int, n_classes: int, dropout: float = 0.3):
        super().__init__()
        h = lauenn_hidden_sizes(n_bins, n_classes)
        layers, n = [], n_bins
        for m in h:
            layers += [nn.Linear(n, m), nn.ReLU(), nn.Dropout(dropout)]
            n = m
        layers.append(nn.Linear(n, n_classes))
        self.net = nn.Sequential(*layers)
        self.hparams = {'arch': 'dense', 'n_bins': n_bins, 'n_classes': n_classes, 'dropout': dropout}

    def forward(self, x):
        return self.net(x)


class ResBlock1D(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 5):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, k, padding=k // 2, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, padding=k // 2, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.skip = nn.Conv1d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()

    def forward(self, x):
        y = F.gelu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.gelu(y + self.skip(x))


class LaueNNConv1D(nn.Module):
    """1D CNN along the angular distance axis: 2 input channels (histogram, distance coordinate), 4 residual blocks
    (widths, kernel 5) with average pooling / 2 after the first 3 (160 -> 20 bins), flatten, FC 512, GELU, dropout,
    FC n_classes. The distance of a peak matters (it is the angle between 2 reflections): no global pooling, and the
    coordinate channel gives the position to the convolutions"""

    def __init__(self, n_bins: int, n_classes: int, widths=(32, 64, 128, 192), hidden: int = 512,
                 dropout: float = 0.1):
        super().__init__()
        blocks, cin = [], 2
        for k, w in enumerate(widths):
            blocks.append(ResBlock1D(cin, w))
            if k < len(widths) - 1:
                blocks.append(nn.AvgPool1d(2))
            cin = w
        self.encoder = nn.Sequential(*blocks)
        n_out = n_bins // 2 ** (len(widths) - 1)
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(widths[-1] * n_out, hidden), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, n_classes))
        self.register_buffer('coord', torch.linspace(0., 1., n_bins)[None, None, :], persistent=False)
        self.hparams = {'arch': 'cnn1d', 'n_bins': n_bins, 'n_classes': n_classes, 'widths': list(widths),
                        'hidden': hidden, 'dropout': dropout}

    def forward(self, x):
        x = torch.cat([x[:, None, :], self.coord.expand(len(x), 1, -1)], 1)
        return self.head(self.encoder(x))


def build(hparams: dict) -> nn.Module:
    h = dict(hparams)
    arch = h.pop('arch')
    if arch == 'dense':
        return LaueNNDense(**h)
    if arch == 'cnn1d':
        h['widths'] = tuple(h['widths'])
        return LaueNNConv1D(**h)
    raise ValueError(f'unknown LaueNN-GPU architecture {arch}')
