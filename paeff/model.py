"""Unified PAEFF model combining BTSFT and branch-wise PBDA heads."""

from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .adaptation import BranchDomainClassifier
from .btsft import (
    CrossModalEncoder,
    IntraModalEncoder,
    JointMultimodalEncoder,
    StreamAttentionFusion,
    TokenAttentionPool,
)
from .tokenizers import (
    EEGSpatialTokenizer,
    EEGTemporalTokenizer,
    FNIRSSpatialTokenizer,
    FNIRSTemporalTokenizer,
)


class PAEFF(nn.Module):
    """Progressive Adaptive EEG-fNIRS Fusion Framework (PAEFF).

    Combines a three-branch temporal-spatial fusion Transformer (BTSFT) with
    optional branch-wise domain-adversarial heads (PBDA) for subject-independent
    multimodal emotion decoding.
    """

    def __init__(
        self,
        eeg_channels: int,
        fnirs_channels: int,
        eeg_time: int,
        fnirs_time: int,
        num_classes: int,
        num_subjects: Optional[int] = None,
        emb_size: int = 64,
        depth: Tuple[int, int] = (1, 1),
        num_heads: int = 4,
        expansion: int = 2,
        conv_dropout: float = 0.35,
        fnirs_dropout: float = 0.45,
        trans_dropout: float = 0.35,
        cls_dropout: float = 0.35,
        n_bands: int = 5,
        n_temporal_tokens: int = 12,
        cross_gate_init: float = 0.25,
        gate_init: Sequence[float] = (1.0, 0.55, 1.15),
        fusion_stream_bias: Sequence[float] = (0.2, -0.2, 0.5, -0.2),
        use_topo_cls: bool = True,
        modality_mode: str = "both",
        dim_mode: str = "ts",
        use_pbda: bool = True,
    ) -> None:
        super().__init__()
        self.modality_mode = modality_mode
        self.dim_mode = dim_mode
        self.use_topo_cls = use_topo_cls
        self.num_subjects = num_subjects
        self.use_pbda = use_pbda and (num_subjects is not None)

        # 1. Intra-modal convolutional-spectral tokenizers
        self.eeg_spatial_tok = EEGSpatialTokenizer(
            emb_size, conv_dropout, eeg_channels, eeg_time=eeg_time, n_bands=n_bands
        )
        self.eeg_temporal_tok = EEGTemporalTokenizer(
            emb_size, conv_dropout, eeg_channels, eeg_time=eeg_time, n_bands=n_bands, n_tokens=n_temporal_tokens
        )
        self.fnirs_spatial_tok = FNIRSSpatialTokenizer(emb_size, fnirs_dropout, fnirs_channels, fnirs_time)
        self.fnirs_temporal_tok = FNIRSTemporalTokenizer(
            emb_size, fnirs_dropout, fnirs_channels, fnirs_time, n_tokens=n_temporal_tokens
        )

        eeg_s_tokens = 4 if eeg_channels == 2 else eeg_channels
        fnirs_s_tokens = 8 if fnirs_channels == 24 else (36 if fnirs_channels == 72 else fnirs_channels)
        self.t_lengths = [n_temporal_tokens + 1, n_temporal_tokens + 1]
        self.s_lengths = [eeg_s_tokens + 1, fnirs_s_tokens + 1]

        # 2. Global intra-modal encoders (D=1 default)
        self.eeg_t_encoder = IntraModalEncoder(depth[0], emb_size, num_heads, n_temporal_tokens, expansion, trans_dropout)
        self.fnirs_t_encoder = IntraModalEncoder(depth[0], emb_size, num_heads, n_temporal_tokens, expansion, trans_dropout)
        self.eeg_s_encoder = IntraModalEncoder(depth[0], emb_size, num_heads, eeg_s_tokens, expansion, trans_dropout)
        self.fnirs_s_encoder = IntraModalEncoder(depth[0], emb_size, num_heads, fnirs_s_tokens, expansion, trans_dropout)

        # 3. Joint Multimodal Representation (JMR) and bidirectional CrossEncoders
        self.t_jmr = JointMultimodalEncoder(1, emb_size, num_heads, expansion, trans_dropout)
        self.s_jmr = JointMultimodalEncoder(1, emb_size, num_heads, expansion, trans_dropout)
        self.eeg_t_cross = CrossModalEncoder(depth[1], emb_size, num_heads, expansion, trans_dropout, init_gate=cross_gate_init)
        self.fnirs_t_cross = CrossModalEncoder(depth[1], emb_size, num_heads, expansion, trans_dropout, init_gate=cross_gate_init)
        self.eeg_s_cross = CrossModalEncoder(depth[1], emb_size, num_heads, expansion, trans_dropout, init_gate=cross_gate_init)
        self.fnirs_s_cross = CrossModalEncoder(depth[1], emb_size, num_heads, expansion, trans_dropout, init_gate=cross_gate_init)

        # 4. Token pooling and three-branch attention fusion
        self.pool_et = TokenAttentionPool(emb_size)
        self.pool_es = TokenAttentionPool(emb_size)
        self.pool_ft = TokenAttentionPool(emb_size)
        self.pool_fs = TokenAttentionPool(emb_size)
        self.pool_etc = TokenAttentionPool(emb_size)
        self.pool_ftc = TokenAttentionPool(emb_size)
        self.pool_esc = TokenAttentionPool(emb_size)
        self.pool_fsc = TokenAttentionPool(emb_size)

        self.fusion_cross = StreamAttentionFusion(emb_size, max_streams=4, init_bias=fusion_stream_bias)
        self.fusion_eeg = StreamAttentionFusion(emb_size, max_streams=2, init_bias=(0.0, 0.3))
        self.fusion_fnirs = StreamAttentionFusion(emb_size, max_streams=2, init_bias=(0.0, 0.2))

        self.ln_cross = nn.LayerNorm(emb_size)
        self.ln_eeg = nn.LayerNorm(emb_size)
        self.ln_fnirs = nn.LayerNorm(emb_size)
        self.feat_drop = nn.Dropout(cls_dropout)

        self.head_eeg = nn.Linear(emb_size, num_classes)
        self.head_fnirs = nn.Linear(emb_size, num_classes)
        self.head_cross = nn.Linear(emb_size, num_classes)
        self.branch_logits = nn.Parameter(torch.tensor(list(gate_init), dtype=torch.float32))

        # 5. Optional PBDA branch-wise domain classifiers (omitted during inference)
        if self.use_pbda:
            self.dom_cross = BranchDomainClassifier(emb_size, num_subjects)
            self.dom_eeg = BranchDomainClassifier(emb_size, num_subjects)
            self.dom_fnirs = BranchDomainClassifier(emb_size, num_subjects)

    def get_branch_weights(self) -> torch.Tensor:
        """Return normalized learnable branch gating weights [omega_eeg, omega_fnirs, omega_cross]."""
        return F.softmax(self.branch_logits, dim=0)

    def forward(
        self,
        eeg: torch.Tensor,
        fnirs: torch.Tensor,
        alpha: float = 0.0,
        return_aux: bool = False,
        mix_params: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Union[torch.Tensor, Dict[str, Optional[torch.Tensor]]]:
        s_e_tok, e_topo = self.eeg_spatial_tok(eeg)
        s_f_tok, f_topo = self.fnirs_spatial_tok(fnirs)
        t_e_tok = self.eeg_temporal_tok(eeg)
        t_f_tok = self.fnirs_temporal_tok(fnirs)

        if mix_params is not None:
            idx_e, idx_f, lam_e, lam_f = mix_params
            le = lam_e.view(-1, 1, 1)
            lf = lam_f.view(-1, 1, 1)
            s_e_tok = le * s_e_tok + (1.0 - le) * s_e_tok[idx_e]
            e_topo = le * e_topo + (1.0 - le) * e_topo[idx_e]
            t_e_tok = le * t_e_tok + (1.0 - le) * t_e_tok[idx_e]
            s_f_tok = lf * s_f_tok + (1.0 - lf) * s_f_tok[idx_f]
            f_topo = lf * f_topo + (1.0 - lf) * f_topo[idx_f]
            t_f_tok = lf * t_f_tok + (1.0 - lf) * t_f_tok[idx_f]

        use_t = self.dim_mode in ("ts", "t")
        use_s = self.dim_mode in ("ts", "s")
        use_e = self.modality_mode in ("both", "eeg")
        use_f = self.modality_mode in ("both", "fnirs")

        et_out = self.eeg_t_encoder(t_e_tok) if (use_e and use_t) else None
        ft_out = self.fnirs_t_encoder(t_f_tok) if (use_f and use_t) else None
        es_out = self.eeg_s_encoder(s_e_tok, e_topo if self.use_topo_cls else None) if (use_e and use_s) else None
        fs_out = self.fnirs_s_encoder(s_f_tok, f_topo if self.use_topo_cls else None) if (use_f and use_s) else None

        cross_streams = []
        if use_e and use_f and use_t:
            t_jmr = self.t_jmr(et_out, ft_out, self.t_lengths)
            cross_streams.extend(
                [self.pool_etc(self.eeg_t_cross(et_out, t_jmr)), self.pool_ftc(self.fnirs_t_cross(ft_out, t_jmr))]
            )
        if use_e and use_f and use_s:
            s_jmr = self.s_jmr(es_out, fs_out, self.s_lengths)
            cross_streams.extend(
                [self.pool_esc(self.eeg_s_cross(es_out, s_jmr)), self.pool_fsc(self.fnirs_s_cross(fs_out, s_jmr))]
            )

        eeg_streams = [f for f in (self.pool_et(et_out) if et_out is not None else None,
                                   self.pool_es(es_out) if es_out is not None else None) if f is not None]
        fnirs_streams = [f for f in (self.pool_ft(ft_out) if ft_out is not None else None,
                                     self.pool_fs(fs_out) if fs_out is not None else None) if f is not None]

        eeg_z = self.feat_drop(self.ln_eeg(self.fusion_eeg(eeg_streams))) if eeg_streams else None
        fnirs_z = self.feat_drop(self.ln_fnirs(self.fusion_fnirs(fnirs_streams))) if fnirs_streams else None
        cross_z = self.feat_drop(self.ln_cross(self.fusion_cross(cross_streams))) if cross_streams else None

        if use_e and use_f:
            l_eeg = self.head_eeg(eeg_z)
            l_fnirs = self.head_fnirs(fnirs_z)
            l_cross = self.head_cross(cross_z)
            weights = self.get_branch_weights()
            logits = weights[0] * l_eeg + weights[1] * l_fnirs + weights[2] * l_cross
        elif use_e:
            l_eeg = self.head_eeg(eeg_z)
            l_fnirs, l_cross = None, None
            logits = l_eeg
            cross_z, fnirs_z = eeg_z, eeg_z
        else:
            l_fnirs = self.head_fnirs(fnirs_z)
            l_eeg, l_cross = None, None
            logits = l_fnirs
            cross_z, eeg_z = fnirs_z, fnirs_z

        if not return_aux:
            return logits

        dom_preds = None
        if self.use_pbda and alpha > 0.0:
            dom_preds = (
                self.dom_cross(cross_z, alpha),
                self.dom_eeg(eeg_z, alpha),
                self.dom_fnirs(fnirs_z, alpha),
            )

        return {
            "logits": logits,
            "logits_eeg": l_eeg,
            "logits_fnirs": l_fnirs,
            "logits_cross": l_cross,
            "dom_preds": dom_preds,
            "branch_weights": self.get_branch_weights().detach(),
        }
