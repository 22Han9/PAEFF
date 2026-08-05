'''
This script implements intra-modality local feature extraction modules for EEG and fNIRS.
Separate spatial and temporal convolution branches are built for two modalities.
SWConv2d (depthwise + pointwise conv) is used as basic block to extract spatial/temporal features.
SpatialConvLayer and TemporalConvLayer encapsulate dual-modal extraction pipelines for unified calling.
'''
import numpy as np
import torch
from torch import nn as nn
channel_seq = list(range(72))

class SWConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding=(0, 0), stride=(1, 1), bias=False):
        super().__init__()
        self.in_channels = in_channels
        self.depth_conv = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, padding=padding,
                                    groups=in_channels, stride=stride, bias=bias)
        self.point_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def channel_shuffle(self, x):
        groups = self.in_channels
        batch_size, num_channels, height, width = x.data.size()
        channels_per_group = num_channels // groups
        x = x.view(batch_size, groups, channels_per_group, height, width)
        x = torch.transpose(x, 1, 2).contiguous()
        x = x.view(batch_size, -1, height, width)
        return x

    def forward(self, x):
        x = self.depth_conv(x)
        x = self.point_conv(x)
        return x

class EEGSpatialConvLayer(nn.Module):
    def __init__(self, emb_size, dropout, eeg_channels=32, bias=False):
        self.dropout = dropout
        super().__init__()
        pooling_kernel = [4, 2, 5]
        self.eeg_block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=emb_size, kernel_size=(1, 15), padding=(0, 15 // 2), bias=bias),
            nn.BatchNorm2d(emb_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.AvgPool2d((1, pooling_kernel[0])),
        )
        self.eeg_block2 = nn.Sequential(
            SWConv2d(in_channels=emb_size, out_channels=emb_size, kernel_size=(1, 15), padding=(0, 15 // 2), bias=bias),
            nn.BatchNorm2d(emb_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.AvgPool2d((1, pooling_kernel[1])),
        )
        self.eeg_block3 = nn.Sequential(
            SWConv2d(in_channels=emb_size, out_channels=emb_size, kernel_size=(1, 15), padding=(0, 15 // 2), bias=bias),
            nn.BatchNorm2d(emb_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.AvgPool2d((1, pooling_kernel[2])),
        )
        self.temporal_pooling = nn.AdaptiveAvgPool2d((32, 1))

    def forward(self, eeg):
        if eeg.ndim == 3:
            eeg = eeg.unsqueeze(1)
        eeg = self.eeg_block1(eeg)
        eeg = self.eeg_block2(eeg)
        eeg = self.eeg_block3(eeg)
        outputs = self.temporal_pooling(eeg)
        return outputs

class NIRSSpatialConvLayer(nn.Module):
    def __init__(self, emb_size, dropout, bias=False):
        super().__init__()
        pooling_kernel = [2, 2]
        self.dropout = dropout
        self.nirs_block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=emb_size, kernel_size=(1, 3), padding=(0, 3 // 2), stride=(1, 1), bias=bias),
            nn.BatchNorm2d(emb_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.AvgPool2d((1, pooling_kernel[0])),
        )
        self.nirs_block2 = nn.Sequential(
            SWConv2d(in_channels=emb_size, out_channels=emb_size, kernel_size=(1, 3), padding=(0, 3 // 2), stride=(1, 1), bias=bias),
            nn.BatchNorm2d(emb_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )
        self.nirs_block3 = nn.Sequential(
            SWConv2d(in_channels=emb_size, out_channels=emb_size, kernel_size=(1, 3), padding=(0, 3 // 2), stride=(1, 1), bias=bias),
            nn.BatchNorm2d(emb_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.AvgPool2d((1, pooling_kernel[1])),
        )
        self.temporal_pooling = nn.AdaptiveAvgPool2d((72, 1))

    def forward(self, nirs):
        nirs = nirs[:, channel_seq, :]
        if nirs.ndim == 3:
            nirs = nirs.unsqueeze(1)
        nirs = self.nirs_block1(nirs)
        nirs = self.nirs_block2(nirs)
        nirs = self.nirs_block3(nirs)
        outputs = self.temporal_pooling(nirs)
        return outputs

class EEGTemporalConvLayer(nn.Module):
    def __init__(self, emb_size, dropout, eeg_channels=32, bias=False):
        self.dropout = dropout
        super().__init__()
        pooling_kernel = [4, 5]
        self.eeg_block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=emb_size // 1, kernel_size=(1, 15), padding=(0, 15 // 2), bias=bias),
            nn.BatchNorm2d(emb_size // 1),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.AvgPool2d((1, pooling_kernel[0])),
        )
        self.eeg_block2 = nn.Sequential(
            SWConv2d(in_channels=emb_size // 1, out_channels=emb_size // 1, kernel_size=(eeg_channels, 1), bias=bias),
            nn.BatchNorm2d(emb_size // 1),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )
        self.eeg_block3 = nn.Sequential(
            SWConv2d(in_channels=emb_size // 1, out_channels=emb_size, kernel_size=(1, 15), padding=(0, 15 // 2), bias=bias),
            nn.BatchNorm2d(emb_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.AvgPool2d((1, pooling_kernel[1])),
        )
        self.temporal_token_pooling = nn.AdaptiveAvgPool2d((1, 12))

    def forward(self, eeg):
        if eeg.ndim == 3:
            eeg = eeg.unsqueeze(1)
        eeg = self.eeg_block1(eeg)
        eeg = self.eeg_block2(eeg)
        eeg = self.eeg_block3(eeg)
        eeg = self.temporal_token_pooling(eeg)
        return eeg

class NIRSTemporalConvLayer(nn.Module):
    def __init__(self, emb_size, dropout, nirs_channels=72, bias=False):
        super().__init__()
        pooling_kernel = [2, 2]
        self.dropout = dropout
        self.nirs_block1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=emb_size // 1, kernel_size=(1, 3), padding=(0, 3 // 2), bias=bias),
            nn.BatchNorm2d(emb_size // 1),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.AvgPool2d((1, pooling_kernel[0])),
        )
        self.nirs_block2 = nn.Sequential(
            SWConv2d(in_channels=emb_size // 1, out_channels=emb_size // 1, kernel_size=(nirs_channels, 1), padding=(0, 0), bias=bias),
            nn.BatchNorm2d(emb_size // 1),
            nn.ReLU(),
            nn.Dropout(self.dropout),
        )
        self.nirs_block3 = nn.Sequential(
            SWConv2d(in_channels=emb_size // 1, out_channels=emb_size, kernel_size=(1, 3), padding=(0, 3 // 2), bias=bias),
            nn.BatchNorm2d(emb_size),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.AvgPool2d((1, pooling_kernel[1])),
        )
        self.temporal_token_pooling = nn.AdaptiveAvgPool2d((1, 12))

    def forward(self, nirs):
        nirs = nirs[:, channel_seq, :]
        if nirs.ndim == 3:
            nirs = nirs.unsqueeze(1)
        nirs = self.nirs_block1(nirs)
        nirs = self.nirs_block2(nirs)
        nirs = self.nirs_block3(nirs)
        nirs = self.temporal_token_pooling(nirs)
        return nirs

class SpatialConvLayer(nn.Module):
    def __init__(self, emb_size, dropout):
        super().__init__()
        self.eeg_spatial_projection = EEGSpatialConvLayer(emb_size, dropout, bias=True)
        self.nirs_spatial_projection = NIRSSpatialConvLayer(emb_size, dropout, bias=True)

    def forward(self, eeg, nirs):
        spatial_eeg_features = self.eeg_spatial_projection(eeg)
        spatial_nirs_features = self.nirs_spatial_projection(nirs)
        return spatial_eeg_features, spatial_nirs_features

class TemporalConvLayer(nn.Module):
    def __init__(self, emb_size, dropout, eeg_channels=32, nirs_channels=72):
        super().__init__()
        self.eeg_temporal_projection = EEGTemporalConvLayer(emb_size, dropout, eeg_channels=eeg_channels)
        self.nirs_temporal_projection = NIRSTemporalConvLayer(emb_size, dropout, nirs_channels=nirs_channels)

    def forward(self, eeg, nirs):
        temporal_eeg_features = self.eeg_temporal_projection(eeg)
        temporal_nirs_features = self.nirs_temporal_projection(nirs)
        return temporal_eeg_features, temporal_nirs_features
