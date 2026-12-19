"""Core Branch-Aware Temporal-Spatial Fusion Transformer (BTSFT) building blocks."""

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    """Learnable positional embedding for tokenized EEG/fNIRS sequences."""

    def __init__(self, num_tokens: int, emb_size: int) -> None:
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(1, num_tokens + 1, emb_size) * 0.08)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.embedding


class ModalityEmbedding(nn.Module):
    """Learnable modality-type embedding distinguishing EEG and fNIRS tokens in JMR."""

    def __init__(self, emb_size: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(2, emb_size)

    def forward(self, x: torch.Tensor, modality_lengths: Sequence[int]) -> torch.Tensor:
        batch_size = x.size(0)
        token_types = torch.ones(
            batch_size, modality_lengths[0] + modality_lengths[1], dtype=torch.long, device=x.device
        )
        token_types[:, modality_lengths[0] :] = 0
        return x + self.embedding(token_types)


class MultiHeadAttention(nn.Module):
    """Scaled dot-product multi-head attention."""

    def __init__(self, emb_size: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = emb_size // num_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(emb_size, emb_size, bias=False)
        self.k_proj = nn.Linear(emb_size, emb_size, bias=False)
        self.v_proj = nn.Linear(emb_size, emb_size, bias=False)
        self.out_proj = nn.Sequential(nn.Linear(emb_size, emb_size, bias=False), nn.Dropout(dropout))

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        b, nq, c = query.shape
        nk = key.size(1)
        q = self.q_proj(query).view(b, nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(b, nk, self.num_heads, self.head_dim).transpose(1, 2)
        drop_p = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p)
        attn = attn.transpose(1, 2).contiguous().view(b, nq, c)
        return self.out_proj(attn)


class SelfAttentionBlock(nn.Module):
    """Pre-LN Transformer self-attention block."""

    def __init__(self, emb_size: int, num_heads: int, expansion: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(emb_size)
        self.attn = MultiHeadAttention(emb_size, num_heads, dropout)
        self.norm2 = nn.LayerNorm(emb_size)
        self.ffn = nn.Sequential(
            nn.Linear(emb_size, emb_size * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_size * expansion, emb_size),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn(h, h, h)
        x = x + self.ffn(self.norm2(x))
        return x


class GatedCrossAttentionBlock(nn.Module):
    """Residual-gated cross-modal Transformer block for JMR-to-modality injection."""

    def __init__(
        self,
        emb_size: int,
        num_heads: int,
        expansion: int,
        dropout: float,
        init_gate: float = 0.25,
    ) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(emb_size)
        self.norm_kv = nn.LayerNorm(emb_size)
        self.attn = MultiHeadAttention(emb_size, num_heads, dropout)
        self.gamma_attn = nn.Parameter(torch.tensor(init_gate, dtype=torch.float32))
        self.norm_ffn = nn.LayerNorm(emb_size)
        self.ffn = nn.Sequential(
            nn.Linear(emb_size, emb_size * expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_size * expansion, emb_size),
            nn.Dropout(dropout),
        )
        self.gamma_ffn = nn.Parameter(torch.tensor(init_gate, dtype=torch.float32))

    def forward(self, query_seq: torch.Tensor, context_seq: torch.Tensor) -> torch.Tensor:
        ctx = self.norm_kv(context_seq)
        query_seq = query_seq + torch.tanh(self.gamma_attn) * self.attn(self.norm_q(query_seq), ctx, ctx)
        query_seq = query_seq + torch.tanh(self.gamma_ffn) * self.ffn(self.norm_ffn(query_seq))
        return query_seq


class IntraModalEncoder(nn.Module):
    """Intra-modal self-attention encoder with learnable [CLS] token and positional encoding."""

    def __init__(
        self,
        depth: int,
        emb_size: int,
        num_heads: int,
        num_tokens: int,
        expansion: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.randn(1, 1, emb_size) * 0.02)
        self.pos_encoding = PositionalEncoding(num_tokens, emb_size)
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(emb_size, num_heads, expansion, dropout) for _ in range(depth)]
        )

    def forward(self, x: torch.Tensor, topo_cls: Optional[torch.Tensor] = None) -> torch.Tensor:
        cls = self.cls_token.expand(x.size(0), -1, -1)
        if topo_cls is not None:
            cls = cls + topo_cls
        seq = self.pos_encoding(torch.cat([cls, x], dim=1))
        for block in self.blocks:
            seq = block(seq)
        return seq


class JointMultimodalEncoder(nn.Module):
    """Constructs the Joint Multimodal Representation (JMR) from paired modality sequences."""

    def __init__(self, depth: int, emb_size: int, num_heads: int, expansion: int, dropout: float) -> None:
        super().__init__()
        self.modality_embedding = ModalityEmbedding(emb_size)
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(emb_size, num_heads, expansion, dropout) for _ in range(depth)]
        )

    def forward(
        self,
        eeg_seq: torch.Tensor,
        fnirs_seq: torch.Tensor,
        modality_lengths: Sequence[int],
    ) -> torch.Tensor:
        joint = self.modality_embedding(torch.cat([eeg_seq, fnirs_seq], dim=1), modality_lengths)
        for block in self.blocks:
            joint = block(joint)
        return joint


class CrossModalEncoder(nn.Module):
    """Stack of residual-gated cross-modal Transformer blocks."""

    def __init__(
        self,
        depth: int,
        emb_size: int,
        num_heads: int,
        expansion: int,
        dropout: float,
        init_gate: float = 0.25,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                GatedCrossAttentionBlock(emb_size, num_heads, expansion, dropout, init_gate=init_gate)
                for _ in range(depth)
            ]
        )

    def forward(self, query_seq: torch.Tensor, context_seq: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            query_seq = block(query_seq, context_seq)
        return query_seq


class TokenAttentionPool(nn.Module):
    """Combines [CLS] representation with attention-weighted pooling over sequence tokens."""

    def __init__(self, emb_size: int) -> None:
        super().__init__()
        self.scorer = nn.Linear(emb_size, 1, bias=False)

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        cls_feat = seq[:, 0]
        tokens = seq[:, 1:]
        weights = F.softmax(self.scorer(tokens), dim=1)
        pooled = (weights * tokens).sum(dim=1)
        return 0.6 * cls_feat + 0.4 * pooled


class StreamAttentionFusion(nn.Module):
    """Attention-based fusion across temporal/spatial or cross-modal feature streams."""

    def __init__(
        self,
        emb_size: int,
        max_streams: int = 4,
        init_bias: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(emb_size, 1))
        nn.init.xavier_uniform_(self.weight)
        bias = torch.tensor(list(init_bias), dtype=torch.float32) if init_bias is not None else torch.zeros(max_streams)
        self.stream_bias = nn.Parameter(bias)
        self.last_weights: Optional[torch.Tensor] = None

    def forward(self, streams: List[torch.Tensor]) -> torch.Tensor:
        n_streams = len(streams)
        if n_streams == 1:
            self.last_weights = torch.ones(streams[0].size(0), 1, device=streams[0].device)
            return streams[0]
        logits = torch.cat([s @ self.weight for s in streams], dim=-1) + self.stream_bias[:n_streams].unsqueeze(0)
        self.last_weights = F.softmax(logits, dim=-1)
        return sum(s * self.last_weights[:, idx : idx + 1] for idx, s in enumerate(streams))
