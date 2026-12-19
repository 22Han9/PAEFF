"""Modality-specific temporal and spatial tokenizers for EEG and fNIRS signals."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

CANONICAL_EEG_BANDS = [(1, 4), (4, 8), (8, 14), (14, 30), (30, 45)]
EXTENDED_EEG_BANDS = [
    (1, 4),
    (4, 6),
    (6, 8),
    (8, 10.5),
    (10.5, 13),
    (13, 20),
    (20, 30),
    (30, 45),
]


class DepthwiseSeparableConv2d(nn.Module):
    """Depthwise separable 2D convolution block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Tuple[int, int],
        padding: Tuple[int, int] = (0, 0),
        stride: Tuple[int, int] = (1, 1),
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=in_channels,
            stride=stride,
            bias=bias,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


def _build_spectral_filterbank(n_time: int, fs: float, bands) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = torch.fft.rfftfreq(n_time, d=1.0 / fs)
    bank = torch.zeros(len(freqs), len(bands), dtype=torch.float32)
    for idx, (low, high) in enumerate(bands):
        mask = (freqs >= low) & (freqs < high)
        if mask.sum() == 0:
            nearest = torch.argmin(torch.abs(freqs - 0.5 * (low + high)))
            bank[nearest, idx] = 1.0
        else:
            bank[mask, idx] = 1.0 / float(mask.sum().item())
    total_mask = ((freqs >= 1.0) & (freqs < 45.0)).float()
    total_mask = total_mask / max(float(total_mask.sum().item()), 1.0)
    return bank, total_mask


def _expand_bipolar_eeg(eeg: torch.Tensor) -> torch.Tensor:
    """Append hemispheric asymmetry and mean channels for 2-channel prefrontal EEG."""
    if eeg.size(1) == 2:
        asymmetry = eeg[:, 0:1, :] - eeg[:, 1:2, :]
        average = 0.5 * (eeg[:, 0:1, :] + eeg[:, 1:2, :])
        return torch.cat([eeg, asymmetry, average], dim=1)
    return eeg


def _group_fnirs_chromophores(fnirs: torch.Tensor) -> torch.Tensor:
    """Reshape channel-concatenated fNIRS into (batch, chromophores, optodes, time)."""
    batch_size, channels, steps = fnirs.shape
    if channels == 24:
        return fnirs.view(batch_size, 8, 3, steps).permute(0, 2, 1, 3).contiguous()
    if channels == 72:
        return fnirs.view(batch_size, 2, 36, steps).contiguous()
    return fnirs.unsqueeze(1)


class EEGSpatialTokenizer(nn.Module):
    """Multi-band spectral-spatial EEG tokenizer with topographic summary embedding."""

    def __init__(
        self,
        emb_size: int,
        dropout: float,
        eeg_channels: int,
        eeg_time: int = 2500,
        fs: float = 250.0,
        n_bands: int = 5,
    ) -> None:
        super().__init__()
        self.is_bipolar = eeg_channels == 2
        self.effective_channels = 4 if self.is_bipolar else eeg_channels
        bands = CANONICAL_EEG_BANDS if n_bands == 5 else EXTENDED_EEG_BANDS
        self.n_bands = len(bands)

        filterbank, total_mask = _build_spectral_filterbank(eeg_time, fs, bands)
        self.register_buffer("filterbank", filterbank)
        self.register_buffer("total_mask", total_mask)
        self.register_buffer("hann", torch.hann_window(eeg_time).view(1, 1, -1))

        n_ratios = 4
        feature_dim = self.n_bands * 3 + n_ratios + (self.n_bands * 2 if self.is_bipolar else 0)
        self.channel_scale = nn.Parameter(torch.ones(1, self.effective_channels, feature_dim))
        self.channel_bias = nn.Parameter(torch.zeros(1, self.effective_channels, feature_dim))

        self.token_proj = nn.Sequential(
            nn.Linear(feature_dim, emb_size),
            nn.LayerNorm(emb_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_size, emb_size),
            nn.LayerNorm(emb_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        topo_dim = self.effective_channels * (self.n_bands * 2 + n_ratios) + (
            self.n_bands * 2 if self.is_bipolar else 0
        )
        self.topo_proj = nn.Sequential(
            nn.Dropout(min(0.60, dropout + 0.20)),
            nn.Linear(topo_dim, emb_size),
            nn.LayerNorm(emb_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, eeg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = _expand_bipolar_eeg(eeg)
        windowed = (x - x.mean(dim=-1, keepdim=True)) * self.hann
        spectrum = torch.fft.rfft(windowed, dim=-1)
        psd = spectrum.abs().pow(2) / x.size(-1)

        band_power = torch.matmul(psd, self.filterbank)
        total_power = torch.matmul(psd, self.total_mask).unsqueeze(-1)
        abs_de = 0.5 * torch.log(torch.clamp(band_power, min=1e-6))
        rel_de = 0.5 * (
            torch.log(torch.clamp(band_power, min=1e-6))
            - torch.log(torch.clamp(total_power, min=1e-6))
        )
        spatial_contrast = abs_de - abs_de.mean(dim=1, keepdim=True)

        if self.n_bands == 5:
            ratios = torch.cat(
                [
                    abs_de[..., 3:4] - abs_de[..., 2:3],
                    abs_de[..., 4:5] - abs_de[..., 1:2],
                    abs_de[..., 4:5] - abs_de[..., 2:3],
                    abs_de[..., 3:4] - abs_de[..., 1:2],
                ],
                dim=-1,
            )
        else:
            ratios = torch.cat(
                [
                    abs_de[..., 5:6] - abs_de[..., 3:4],
                    abs_de[..., 7:8] - abs_de[..., 1:2],
                    abs_de[..., 7:8] - abs_de[..., 3:4],
                    abs_de[..., 5:6] - abs_de[..., 1:2],
                ],
                dim=-1,
            )

        features = [abs_de, rel_de, spatial_contrast, ratios]
        coherence = None
        if self.is_bipolar:
            cross_spec = spectrum[:, 0, :] * spectrum[:, 1, :].conj() / x.size(-1)
            denom = torch.sqrt(torch.clamp(band_power[:, 0, :] * band_power[:, 1, :], min=1e-8))
            coh_re = torch.matmul(cross_spec.real, self.filterbank) / denom
            coh_im = torch.matmul(cross_spec.imag, self.filterbank) / denom
            coherence = torch.cat([coh_re, coh_im], dim=-1).clamp(-1.0, 1.0)
            features.append(coherence.unsqueeze(1).expand(-1, self.effective_channels, -1))

        merged = torch.cat(features, dim=-1)
        tokens = self.token_proj(merged * self.channel_scale + self.channel_bias)

        topo_vec = torch.cat([abs_de, rel_de, ratios], dim=-1).reshape(x.size(0), -1)
        if coherence is not None:
            topo_vec = torch.cat([topo_vec, coherence], dim=-1)
        topo_token = self.topo_proj(topo_vec).unsqueeze(1)
        return tokens, topo_token


class EEGTemporalTokenizer(nn.Module):
    """Short-time spectral convolutional tokenizer for temporal EEG dynamics."""

    def __init__(
        self,
        emb_size: int,
        dropout: float,
        eeg_channels: int,
        eeg_time: int = 2500,
        fs: float = 250.0,
        n_bands: int = 5,
        n_tokens: int = 12,
    ) -> None:
        super().__init__()
        self.effective_channels = 4 if eeg_channels == 2 else eeg_channels
        self.win_len = min(500, eeg_time)
        self.step = max(1, (eeg_time - self.win_len) // max(n_tokens - 1, 1))
        self.n_tokens = n_tokens

        bands = CANONICAL_EEG_BANDS if n_bands == 5 else EXTENDED_EEG_BANDS
        filterbank, total_mask = _build_spectral_filterbank(self.win_len, fs, bands)
        self.register_buffer("filterbank", filterbank)
        self.register_buffer("total_mask", total_mask)
        self.register_buffer("hann", torch.hann_window(self.win_len).view(1, 1, 1, -1))

        self.spatial_conv = nn.Conv2d(len(bands) * 2, emb_size, kernel_size=(self.effective_channels, 1))
        self.norm1 = nn.LayerNorm(emb_size)
        self.drop = nn.Dropout(dropout)
        self.temporal_block = nn.Sequential(
            DepthwiseSeparableConv2d(emb_size, emb_size, kernel_size=(1, 3), padding=(0, 1)),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(emb_size)

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        x = _expand_bipolar_eeg(eeg)
        frames = x.unfold(-1, self.win_len, self.step)[:, :, : self.n_tokens, :]
        frames = (frames - frames.mean(dim=-1, keepdim=True)) * self.hann
        psd = torch.fft.rfft(frames, dim=-1).abs().pow(2) / self.win_len

        band_power = torch.matmul(psd, self.filterbank)
        total_power = torch.matmul(psd, self.total_mask).unsqueeze(-1)
        abs_de = 0.5 * torch.log(torch.clamp(band_power, min=1e-6))
        rel_de = 0.5 * (
            torch.log(torch.clamp(band_power, min=1e-6))
            - torch.log(torch.clamp(total_power, min=1e-6))
        )

        feat = torch.cat([abs_de, rel_de], dim=-1).permute(0, 3, 1, 2).contiguous()
        h = self.spatial_conv(feat)
        if h.size(-1) != self.n_tokens:
            h = F.adaptive_avg_pool2d(h, (1, self.n_tokens))
        h = self.drop(F.gelu(self.norm1(h.squeeze(2).transpose(1, 2)))).transpose(1, 2).unsqueeze(2)
        h = self.temporal_block(h) + h
        return self.norm2(h.squeeze(2).transpose(1, 2))


class FNIRSSpatialTokenizer(nn.Module):
    """Hemodynamic spatial tokenizer encoding chromophore profiles and neurovascular coupling."""

    def __init__(
        self,
        emb_size: int,
        dropout: float,
        fnirs_channels: int,
        fnirs_time: int,
    ) -> None:
        super().__init__()
        self.n_chromophores = 3 if fnirs_channels == 24 else (2 if fnirs_channels == 72 else 1)
        self.n_optodes = 8 if fnirs_channels == 24 else (36 if fnirs_channels == 72 else fnirs_channels)

        fs = 25.0 if fnirs_time > 80 else 5.0
        stride = 4 if fnirs_time > 80 else 1
        k1 = 3 if fnirs_time <= 80 else 7
        k2 = 7 if fnirs_time <= 80 else 15
        conv_dim = max(emb_size // 4, 16)
        c1 = conv_dim // 2
        c2 = conv_dim - c1

        self.conv_short = nn.Conv2d(
            self.n_chromophores * 2, c1, kernel_size=(1, k1), stride=(1, stride), padding=(0, k1 // 2)
        )
        self.conv_long = nn.Conv2d(
            self.n_chromophores * 2, c2, kernel_size=(1, k2), stride=(1, stride), padding=(0, k2 // 2)
        )
        self.drop = nn.Dropout(dropout)

        t_grid = torch.linspace(-1.0, 1.0, fnirs_time)
        t2_grid = t_grid.pow(2) - t_grid.pow(2).mean()
        self.register_buffer("t_grid", t_grid.view(1, 1, 1, -1))
        self.register_buffer("t_var", t_grid.pow(2).mean())
        self.register_buffer("t2_grid", t2_grid.view(1, 1, 1, -1))
        self.register_buffer("t2_var", t2_grid.pow(2).mean())

        freqs = torch.fft.rfftfreq(fnirs_time, d=1.0 / fs)
        low_band = ((freqs >= 0.01) & (freqs <= 0.20)).float()
        mid_band = ((freqs > 0.20) & (freqs <= 0.70)).float()
        if low_band.sum() == 0:
            low_band[1] = 1.0
        if mid_band.sum() == 0:
            mid_band[min(3, len(mid_band) - 1)] = 1.0
        hemo_bank = torch.stack([low_band / low_band.sum(), mid_band / mid_band.sum()], dim=-1)
        self.register_buffer("hemo_bank", hemo_bank)
        self.register_buffer("hann", torch.hann_window(fnirs_time).view(1, 1, 1, -1))

        self.has_hbo_hbr = self.n_chromophores >= 2
        stat_dim = self.n_chromophores * 10 + (2 if self.has_hbo_hbr else 0)
        input_dim = stat_dim + conv_dim * 2

        self.channel_scale = nn.Parameter(torch.ones(1, self.n_optodes, input_dim))
        self.channel_bias = nn.Parameter(torch.zeros(1, self.n_optodes, input_dim))

        self.token_proj = nn.Sequential(
            nn.Linear(input_dim, emb_size),
            nn.LayerNorm(emb_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_size, emb_size),
            nn.LayerNorm(emb_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.topo_proj = nn.Sequential(
            nn.Dropout(min(0.60, dropout + 0.15)),
            nn.Linear(self.n_optodes * stat_dim, emb_size),
            nn.LayerNorm(emb_size),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, fnirs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = _group_fnirs_chromophores(fnirs)
        steps = x.size(-1)
        mean_val = x.mean(dim=-1)
        centered = x - mean_val.unsqueeze(-1)
        log_std = 0.5 * torch.log(torch.clamp(centered.pow(2).mean(dim=-1), min=1e-6))
        slope = (centered * self.t_grid).mean(dim=-1) / (self.t_var + 1e-6)
        curvature = (centered * self.t2_grid).mean(dim=-1) / (self.t2_var + 1e-6)

        q_len = max(1, steps // 4)
        q1 = x[..., :q_len].mean(dim=-1)
        q2 = x[..., q_len : 2 * q_len].mean(dim=-1)
        q3 = x[..., 2 * q_len : 3 * q_len].mean(dim=-1)
        q4 = x[..., 3 * q_len :].mean(dim=-1)

        psd = torch.fft.rfft(centered * self.hann, dim=-1).abs().pow(2) / steps
        spec = 0.5 * torch.log(torch.clamp(torch.matmul(psd, self.hemo_bank), min=1e-6))

        stat_parts = [mean_val, log_std, q1, q2, q3, q4, slope, curvature, spec[..., 0], spec[..., 1]]
        if self.has_hbo_hbr:
            hbo, hbr = x[:, 0], x[:, 1]
            hbo_z = (hbo - hbo.mean(-1, keepdim=True)) / (hbo.std(-1, keepdim=True) + 1e-5)
            hbr_z = (hbr - hbr.mean(-1, keepdim=True)) / (hbr.std(-1, keepdim=True) + 1e-5)
            coupling_corr = (hbo_z * hbr_z).mean(dim=-1, keepdim=True).transpose(1, 2)
            coupling_energy = (
                0.5 * torch.log(torch.clamp((hbo - hbr).pow(2).mean(dim=-1, keepdim=True), min=1e-6))
            ).transpose(1, 2)
            stat_parts.extend([coupling_corr, coupling_energy])

        stats = torch.cat(stat_parts, dim=1)

        diff = F.pad(x[..., 1:] - x[..., :-1], (1, 0))
        x_aug = torch.cat([x, diff], dim=1)
        conv_out = self.drop(F.gelu(torch.cat([self.conv_short(x_aug), self.conv_long(x_aug)], dim=1)))
        conv_mean = conv_out.mean(dim=-1)
        conv_logvar = 0.5 * torch.log(torch.clamp(conv_out.var(dim=-1, unbiased=False), min=1e-5))

        merged = torch.cat([stats, conv_mean, conv_logvar], dim=1).transpose(1, 2)
        tokens = self.token_proj(merged * self.channel_scale + self.channel_bias)
        topo_token = self.topo_proj(stats.reshape(x.size(0), -1)).unsqueeze(1)
        return tokens, topo_token


class FNIRSTemporalTokenizer(nn.Module):
    """Multi-scale convolutional tokenizer for temporal fNIRS trajectories."""

    def __init__(
        self,
        emb_size: int,
        dropout: float,
        fnirs_channels: int,
        fnirs_time: int,
        n_tokens: int = 12,
    ) -> None:
        super().__init__()
        self.n_chromophores = 3 if fnirs_channels == 24 else (2 if fnirs_channels == 72 else 1)
        self.n_optodes = 8 if fnirs_channels == 24 else (36 if fnirs_channels == 72 else fnirs_channels)

        stride = 4 if fnirs_time > 80 else 1
        k1 = 3 if fnirs_time <= 80 else 7
        k2 = 7 if fnirs_time <= 80 else 15
        c1 = emb_size // 2
        c2 = emb_size - c1

        self.conv_short = nn.Conv2d(
            self.n_chromophores * 2, c1, kernel_size=(1, k1), stride=(1, stride), padding=(0, k1 // 2)
        )
        self.conv_long = nn.Conv2d(
            self.n_chromophores * 2, c2, kernel_size=(1, k2), stride=(1, stride), padding=(0, k2 // 2)
        )
        self.spatial_conv = nn.Conv2d(emb_size, emb_size, kernel_size=(self.n_optodes, 1))
        self.norm1 = nn.LayerNorm(emb_size)
        self.drop = nn.Dropout(dropout)
        self.temporal_block = nn.Sequential(
            DepthwiseSeparableConv2d(emb_size, emb_size, kernel_size=(1, 3), padding=(0, 1)),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(emb_size)
        self.pool = nn.AdaptiveAvgPool2d((1, n_tokens))

    def forward(self, fnirs: torch.Tensor) -> torch.Tensor:
        x = _group_fnirs_chromophores(fnirs)
        diff = F.pad(x[..., 1:] - x[..., :-1], (1, 0))
        x_aug = torch.cat([x, diff], dim=1)
        h = F.gelu(torch.cat([self.conv_short(x_aug), self.conv_long(x_aug)], dim=1))
        h = self.pool(self.spatial_conv(h))
        h = self.drop(F.gelu(self.norm1(h.squeeze(2).transpose(1, 2)))).transpose(1, 2).unsqueeze(2)
        h = self.temporal_block(h) + h
        return self.norm2(h.squeeze(2).transpose(1, 2))
