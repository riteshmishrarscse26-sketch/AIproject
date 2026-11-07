"""Cross-Modal Attention Mechanism for Multimodal Audio-Visual NSG Detection.

Allows visual and audio score-based representations to interact dynamically
and learn temporal and phonetic-visual correlations (e.g. lip motion and acoustic formants).
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttentionBlock(nn.Module):
    """Bidirectional Multi-Head Cross-Attention Block with Feedforward Network."""

    def __init__(
        self,
        embed_dim: int = 256,
        num_heads: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim

        # Video queries Audio: Q_v, K_a, V_a
        self.cross_attn_v2a = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_v = nn.LayerNorm(embed_dim)

        # Audio queries Video: Q_a, K_v, V_v
        self.cross_attn_a2v = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.norm_a = nn.LayerNorm(embed_dim)

        # Feedforward networks
        self.ffn_v = nn.Sequential(
            nn.Linear(embed_dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, embed_dim),
        )
        self.norm_ffn_v = nn.LayerNorm(embed_dim)

        self.ffn_a = nn.Sequential(
            nn.Linear(embed_dim, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, embed_dim),
        )
        self.norm_ffn_a = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        video_emb: torch.Tensor,
        audio_emb: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Args:

            video_emb: (B, T_v, embed_dim)
            audio_emb: (B, T_a, embed_dim)

        Returns:
            v_out: (B, T_v, embed_dim) Video refined by Audio
            a_out: (B, T_a, embed_dim) Audio refined by Video
            attn_v2a_weights: (B, T_v, T_a)
            attn_a2v_weights: (B, T_a, T_v)
        """
        # Video queries Audio
        v_attn, w_v2a = self.cross_attn_v2a(
            query=video_emb, key=audio_emb, value=audio_emb, need_weights=True
        )
        v_res = self.norm_v(video_emb + self.dropout(v_attn))
        v_out = self.norm_ffn_v(v_res + self.dropout(self.ffn_v(v_res)))

        # Audio queries Video
        a_attn, w_a2v = self.cross_attn_a2v(
            query=audio_emb, key=video_emb, value=video_emb, need_weights=True
        )
        a_res = self.norm_a(audio_emb + self.dropout(a_attn))
        a_out = self.norm_ffn_a(a_res + self.dropout(self.ffn_a(a_res)))

        return v_out, a_out, w_v2a, w_a2v


class CrossModalAttentionFusion(nn.Module):
    """Complete Cross-Modal Attention Architecture with Gated Fusion

    for Audio-Visual NSG Features.
    """

    def __init__(
        self,
        video_in_dim: int = 256,
        audio_in_dim: int = 256,
        joint_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        use_gated_fusion: bool = True,
    ):
        super().__init__()
        self.joint_dim = joint_dim
        self.use_gated = use_gated_fusion

        # Initial projections to common embedding dimension
        self.v_proj = nn.Sequential(
            nn.Linear(video_in_dim, joint_dim),
            nn.LayerNorm(joint_dim),
        )
        self.a_proj = nn.Sequential(
            nn.Linear(audio_in_dim, joint_dim),
            nn.LayerNorm(joint_dim),
        )

        # Positional encodings for temporal sequences
        self.v_pos_enc = nn.Parameter(torch.randn(1, 128, joint_dim) * 0.02)
        self.a_pos_enc = nn.Parameter(torch.randn(1, 128, joint_dim) * 0.02)

        # Cross-Modal Attention Layers
        self.layers = nn.ModuleList(
            [
                CrossModalAttentionBlock(
                    embed_dim=joint_dim,
                    num_heads=num_heads,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

        # Gated fusion unit: learns temporal importance between modalities
        if use_gated_fusion:
            self.gate = nn.Sequential(
                nn.Linear(joint_dim * 2, joint_dim),
                nn.Sigmoid(),
            )
            self.fusion_mlp = nn.Sequential(
                nn.Linear(joint_dim, joint_dim),
                nn.LayerNorm(joint_dim),
                nn.GELU(),
                nn.Linear(joint_dim, joint_dim),
            )
        else:
            self.fusion_mlp = nn.Sequential(
                nn.Linear(joint_dim * 2, joint_dim),
                nn.LayerNorm(joint_dim),
                nn.GELU(),
                nn.Linear(joint_dim, joint_dim),
            )

        self.temporal_pool = nn.AdaptiveAvgPool1d(1)

    def forward(
        self,
        video_features: torch.Tensor,
        audio_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Args:

            video_features: (B, T, video_in_dim)
            audio_features: (B, T, audio_in_dim)

        Returns:
            fused_seq: (B, T, joint_dim)
            fused_pooled: (B, joint_dim)
            attn_weights_dict: Dict containing attention weights
        """
        b, t_v, _ = video_features.shape
        _, t_a, _ = audio_features.shape

        v = self.v_proj(video_features) + self.v_pos_enc[:, :t_v, :]
        a = self.a_proj(audio_features) + self.a_pos_enc[:, :t_a, :]

        attn_v2a_list = []
        attn_a2v_list = []

        for layer in self.layers:
            v, a, w_v2a, w_a2v = layer(v, a)
            attn_v2a_list.append(w_v2a)
            attn_a2v_list.append(w_a2v)

        # Cross-modal fusion
        if self.use_gated:
            gate_val = self.gate(torch.cat([v, a], dim=-1))  # (B, T, joint_dim)
            fused_seq = gate_val * v + (1.0 - gate_val) * a
            fused_seq = self.fusion_mlp(fused_seq)
        else:
            fused_seq = self.fusion_mlp(torch.cat([v, a], dim=-1))

        # Temporal pooling: (B, joint_dim)
        fused_pooled = self.temporal_pool(fused_seq.transpose(1, 2)).squeeze(-1)

        attn_dict = {
            "attn_v2a": attn_v2a_list[-1],
            "attn_a2v": attn_a2v_list[-1],
        }

        return fused_seq, fused_pooled, attn_dict
