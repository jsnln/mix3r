# Run trellis and pi3 blocks fully in parallel

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from .pi3_modules.dinov2.layers import Mlp
from .pi3_modules.dinov2.layers.layer_scale import LayerScale
from .pi3_modules.layers.block import BlockRope as Pi3Block
from .pi3_modules.layers.attention import FlashAttentionRope, MoTFlashAttentionRopeV3
from .pi3_modules.layers.pos_embed import RoPE2D, PositionGetter
from .trellis_modules.modules.transformer import ModulatedTransformerCrossBlock as TrellisBlock 
from .trellis_modules.modules.attention import MultiHeadAttention, MoTMultiHeadSelfAttention
from .trellis_modules.modules.transformer.blocks import FeedForwardNet
from functools import partial

# BLOCK_INDEX_MAPPING[i] holds [pi3_block_index, trellis_block_index]
BLOCK_INDEX_MAPPING = [
    [0,  -1],    # intra 0
    [1,   0],    # inter 0
    [2,  -1],    # intra 1
    [3,   1],    # inter 1
    [4,  -1],    # intra 2
    [5,   2],    # inter 2
    [6,   3],    # intra 3
    [7,   4],    # inter 3
    [8,  -1],    # intra 4
    [9,   5],    # inter 4
    [10, -1],    # intra 5
    [11,  6],    # inter 5
    [12,  7],    # intra 6
    [13,  8],    # inter 6
    [14, -1],    # intra 7
    [15,  9],    # inter 7
    [16, -1],    # intra 8
    [17, 10],    # inter 8
    [18, 11],    # intra 9
    [19, 12],    # inter 9
    [20, -1],    # intra 10
    [21, 13],    # inter 10
    [22, -1],    # intra 11
    [23, 14],    # inter 11
    [24, 15],    # intra 12
    [25, 16],    # inter 12
    [26, -1],    # intra 13
    [27, 17],    # inter 13
    [28, -1],    # intra 14
    [29, 18],    # inter 14
    [30, 19],    # intra 15
    [31, 20],    # inter 15
    [32, -1],    # intra 16
    [33, 21],    # inter 16
    [34, 22],    # intra 17
    [35, 23],    # inter 17
]

class Mix3RBlockTypeA(nn.Module):
    """
    Merged blocks where there's only a Pi3 local block without corresponding Trellis block
    """
    def __init__(self,
                 dim,
                 num_heads,
                 rope_model,
                 mlp_ratio=4,
                 init_values=0.01,
                 ):
        super().__init__()

        self.pi3_norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.pi3_attn = FlashAttentionRope(dim, num_heads=num_heads, qkv_bias=True, proj_bias=True, qk_norm=True, rope=rope_model)
        self.pi3_ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.pi3_norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.pi3_mlp = Mlp(in_features=dim, hidden_features=int(dim*mlp_ratio), act_layer=nn.GELU, bias=True)
        self.pi3_ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()

    def forward(self, atf_h: torch.Tensor, tls_h: torch.Tensor, pi3_h: torch.Tensor, t_emb: torch.Tensor, pos: torch.Tensor):
        """
        Forwards a Pi3 local attention block only.

        tls_h:  [B, 4096, 1024]
        pi3_h:  [B, V, 5+1369, 1024], already concatenated with register tokens
        t_emb:  [B,], already processed by t_embedder
        pos:    [B, V, 5+1369, 2]
        """
        B, V, T_im, _ = pi3_h.shape

        pi3_h = pi3_h.view(B*V, T_im, -1)
        pos = pos.view(B*V, T_im, -1)
        pi3_h = pi3_h + self.pi3_ls1(self.pi3_attn(self.pi3_norm1(pi3_h), xpos=pos))
        pi3_h = pi3_h + self.pi3_ls2(self.pi3_mlp(self.pi3_norm2(pi3_h)))

        return atf_h, tls_h, pi3_h.view(B, V, T_im, -1)

class Mix3RBlockTypeB(nn.Module):
    """
    Merged blocks where there's Pi3's tokens is rerouted to its corresponding Trellis block through CA
    """
    def __init__(self,
                 dim,
                 num_heads,
                 rope_model,
                 mlp_ratio=4,
                 init_values=0.01,
                 ):
        super().__init__()

        self.atf_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.atf_norm2 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.atf_norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.atf_cross_attn = MultiHeadAttention(dim, ctx_channels=dim, num_heads=num_heads, type="cross", attn_mode="full", qkv_bias=True, qk_rms_norm=False)
        self.atf_mlp = FeedForwardNet(dim, mlp_ratio=mlp_ratio)
        self.atf_adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

        self.tls_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.tls_norm2 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.tls_norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.tls_cross_attn = MultiHeadAttention(dim, ctx_channels=dim, num_heads=num_heads, type="cross", attn_mode="full", qkv_bias=True, qk_rms_norm=False)
        self.tls_mlp = FeedForwardNet(dim, mlp_ratio=mlp_ratio)
        self.tls_adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

        self.mix_atftls_attn = MoTMultiHeadSelfAttention(dim, num_heads=num_heads, qkv_bias=True, use_rope=False, qk_rms_norm=True)
        
        self.pi3_norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.pi3_attn = FlashAttentionRope(dim, num_heads=num_heads, qkv_bias=True, proj_bias=True, qk_norm=True, rope=rope_model)
        self.pi3_ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.pi3_norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.pi3_mlp = Mlp(in_features=dim, hidden_features=int(dim*mlp_ratio), act_layer=nn.GELU, bias=True)
        self.pi3_ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()


    def forward(self, atf_h: torch.Tensor, tls_h: torch.Tensor, pi3_h: torch.Tensor, t_emb: torch.Tensor, pos: torch.Tensor):
        """
        Forwards a Pi3 local attention block only.

        atf_h:   [B,    1, 1024]
        tls_h:   [B, 4096, 1024]
        pi3_h:   [B, V, 5+1369, 1024], already concatenated with register tokens
        t_emb:  [B,], already processed by t_embedder
        pos:    [B, V, 5+1369, 2]
        """
        B, V, T_im, _ = pi3_h.shape

        # Pi3
        pi3_h = pi3_h.view(B*V, T_im, -1)
        pos = pos.view(B*V, T_im, -1)
        pi3_h = pi3_h + self.pi3_ls1(self.pi3_attn(self.pi3_norm1(pi3_h), xpos=pos))
        pi3_h_as_cond = pi3_h
        pi3_h = pi3_h + self.pi3_ls2(self.pi3_mlp(self.pi3_norm2(pi3_h)))

        # Trellis and transform (symmetric architecture)
        atf_shift_msa, atf_scale_msa, atf_gate_msa, atf_shift_mlp, atf_scale_mlp, atf_gate_mlp = self.atf_adaLN_modulation(t_emb).chunk(6, dim=1)
        tls_shift_msa, tls_scale_msa, tls_gate_msa, tls_shift_mlp, tls_scale_mlp, tls_gate_mlp = self.tls_adaLN_modulation(t_emb).chunk(6, dim=1)
        
        atf_attn_res, tls_attn_res = self.mix_atftls_attn(
            self.atf_norm1(atf_h) * (1 + atf_scale_msa[:, None]) + atf_shift_msa[:, None],
            self.tls_norm1(tls_h) * (1 + tls_scale_msa[:, None]) + tls_shift_msa[:, None],
        )

        atf_h = atf_h + atf_gate_msa[:, None] * atf_attn_res
        atf_h = atf_h + self.atf_cross_attn(self.atf_norm2(atf_h), pi3_h_as_cond.view(B, V*T_im, -1))
        atf_h = atf_h + atf_gate_mlp[:, None] * self.atf_mlp(self.atf_norm3(atf_h) * (1 + atf_scale_mlp[:, None]) + atf_shift_mlp[:, None])

        tls_h = tls_h + tls_gate_msa[:, None] * tls_attn_res
        tls_h = tls_h + self.tls_cross_attn(self.tls_norm2(tls_h), pi3_h_as_cond.view(B, V*T_im, -1))
        tls_h = tls_h + tls_gate_mlp[:, None] * self.tls_mlp(self.tls_norm3(tls_h) * (1 + tls_scale_mlp[:, None]) + tls_shift_mlp[:, None])

        return atf_h, tls_h, pi3_h.view(B, V, T_im, -1)

class Mix3RBlockTypeC(nn.Module):
    """
    Merged blocks where all tokens interact through MoT SA
    """
    def __init__(self,
                 dim,
                 num_heads,
                 rope_model,
                 mlp_ratio=4,
                 init_values=0.01,
                 ):
        super().__init__()

        self.atf_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.atf_norm2 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.atf_norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.atf_mlp = FeedForwardNet(dim, mlp_ratio=mlp_ratio)
        self.atf_adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

        self.tls_norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.tls_norm2 = nn.LayerNorm(dim, elementwise_affine=True, eps=1e-6)
        self.tls_norm3 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.tls_mlp = FeedForwardNet(dim, mlp_ratio=mlp_ratio)
        self.tls_adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

        self.mix_atftls_attn = MoTMultiHeadSelfAttention(dim, num_heads=num_heads, qkv_bias=True, use_rope=False, qk_rms_norm=True)

        self.pi3_norm1 = nn.LayerNorm(dim, eps=1e-6)

        # === remove the original pi3 attention ===
        # self.pi3_attn = FlashAttentionRope(dim, num_heads=num_heads, qkv_bias=True, proj_bias=True, qk_norm=True, rope=rope_model)
        # === and change to MOT attention ===
        self.mix_all_attn = MoTFlashAttentionRopeV3(dim, num_heads=num_heads, qkv_bias=True, proj_bias=True, qk_norm=True, rope=rope_model)
        
        self.pi3_ls1 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()
        self.pi3_norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.pi3_mlp = Mlp(in_features=dim, hidden_features=int(dim*mlp_ratio), act_layer=nn.GELU, bias=True)
        self.pi3_ls2 = LayerScale(dim, init_values=init_values) if init_values else nn.Identity()

    def forward(self, atf_h: torch.Tensor, tls_h: torch.Tensor, pi3_h: torch.Tensor, t_emb: torch.Tensor, pi3_pos: torch.Tensor):
        """
        Forwards a Pi3 global attention block and a Trellis block.

        tls_h:  [B, 4096, 1024]
        pi3_h:  [B, V, 5+1369, 1024], already concatenated with register tokens
        t_emb: [B,], already processed by t_embedder
        pos:         [B, V, 5+1369, 2]
        """
        
        ### trellis and transform first
        # transform
        B, _, _ = atf_h.shape
        atf_pos = torch.zeros(B, 1, 2, device=pi3_pos.device, dtype=pi3_pos.dtype)
        atf_shift_msa, atf_scale_msa, atf_gate_msa, atf_shift_mlp, atf_scale_mlp, atf_gate_mlp = self.atf_adaLN_modulation(t_emb).chunk(6, dim=1)
        
        # trellis
        B, T_ss, _ = tls_h.shape
        tls_pos = torch.zeros(B, T_ss, 2, device=pi3_pos.device, dtype=pi3_pos.dtype)
        tls_shift_msa, tls_scale_msa, tls_gate_msa, tls_shift_mlp, tls_scale_mlp, tls_gate_mlp = self.tls_adaLN_modulation(t_emb).chunk(6, dim=1)
        
        atf_attn_res, tls_attn_res = self.mix_atftls_attn(
            self.atf_norm1(atf_h) * (1 + atf_scale_msa[:, None]) + atf_shift_msa[:, None],
            self.tls_norm1(tls_h) * (1 + tls_scale_msa[:, None]) + tls_shift_msa[:, None],
        )

        atf_h = atf_h + atf_gate_msa[:, None] * atf_attn_res
        atf_h_norm2 = self.atf_norm2(atf_h)   # [B, 4096, 1024]

        tls_h = tls_h + tls_gate_msa[:, None] * tls_attn_res
        tls_h_norm2 = self.tls_norm2(tls_h)   # [B, 4096, 1024]

        # pi3
        B, V, T_im, _ = pi3_h.shape
        pi3_pos = pi3_pos.view(B, V*T_im, -1)
        pi3_h = pi3_h.view(B, V*T_im, -1)
        pi3_h_norm1 = self.pi3_norm1(pi3_h)   # [B, V*T_im, 1024]

        # mot attn
        atf_attn_res, tls_attn_res, pi3_attn_res = self.mix_all_attn(atf_h_norm2, tls_h_norm2, pi3_h_norm1, atf_pos, tls_pos, pi3_pos)

        # transform continued
        atf_h = atf_h + atf_attn_res
        atf_h = atf_h + atf_gate_mlp[:, None] * self.atf_mlp(self.atf_norm3(atf_h) * (1 + atf_scale_mlp[:, None]) + atf_shift_mlp[:, None])
        
        # Trellis continued
        tls_h = tls_h + tls_attn_res
        tls_h = tls_h + tls_gate_mlp[:, None] * self.tls_mlp(self.tls_norm3(tls_h) * (1 + tls_scale_mlp[:, None]) + tls_shift_mlp[:, None])
        
        # pi3 continued
        pi3_h = pi3_h + self.pi3_ls1(pi3_attn_res)
        pi3_h = pi3_h + self.pi3_ls2(self.pi3_mlp(self.pi3_norm2(pi3_h)))

        return atf_h, tls_h, pi3_h.view(B, V, T_im, -1)

class Mix3RTransformer(nn.Module):
    def __init__(self, rope_model):
        super().__init__()

        self.block_index_mapping = BLOCK_INDEX_MAPPING
        blocks = []
        for pi3_blockid, trellis_blockid in self.block_index_mapping:

            if trellis_blockid >= 0 and pi3_blockid % 2 == 1:   # global
                block = Mix3RBlockTypeC(dim=1024, num_heads=16, rope_model=rope_model)
            elif trellis_blockid >= 0:  # pi3-to-trellis cross attention
                block = Mix3RBlockTypeB(dim=1024, num_heads=16, rope_model=rope_model)
            else:   # pi3 only
                block = Mix3RBlockTypeA(dim=1024, num_heads=16, rope_model=rope_model)

            blocks.append(block)

        self.blocks = nn.ModuleList(blocks)



# code adapted from 'https://github.com/nianticlabs/marepo/blob/9a45e2bb07e5bb8cb997620088d352b439b13e0e/transformer/transformer.py#L172'
class ResConvBlock(nn.Module):
    """
    1x1 convolution residual block
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.head_skip = nn.Identity() if self.in_channels == self.out_channels else nn.Conv2d(self.in_channels, self.out_channels, 1, 1, 0)
        self.res_conv1 = nn.Linear(self.in_channels, self.out_channels)
        self.res_conv2 = nn.Linear(self.out_channels, self.out_channels)
        self.res_conv3 = nn.Linear(self.out_channels, self.out_channels)

    def forward(self, res):
        x = torch.nn.functional.relu(self.res_conv1(res))
        x = torch.nn.functional.relu(self.res_conv2(x))
        x = torch.nn.functional.relu(self.res_conv3(x))
        res = self.head_skip(res) + x
        return res

class PoseHead(nn.Module):
    def __init__(self, dim=512):
        super().__init__()
        output_dim = dim
        self.res_conv = nn.ModuleList([ResConvBlock(output_dim, output_dim),
                                       ResConvBlock(output_dim, output_dim)])
        self.more_mlps = nn.Sequential(
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
            nn.Linear(output_dim, output_dim),
            nn.ReLU(),
        )
        self.fc_s = nn.Linear(output_dim, 1)
        self.fc_t = nn.Linear(output_dim, 3)
        self.fc_rot = nn.Linear(output_dim, 9)

        nn.init.constant_(self.fc_s.weight, 0.0)
        nn.init.constant_(self.fc_s.bias, 0.0)

    def forward(self, feat):
        B, _, D = feat.shape

        for i in range(2):
            feat = self.res_conv[i](feat)

        feat = feat.view(feat.size(0), -1)

        feat = self.more_mlps(feat)  # [B, D_]
        with torch.amp.autocast(device_type='cuda', enabled=False):
            out_s = self.fc_s(feat.float())  # [B,1]
            out_t = self.fc_t(feat.float())  # [B,3]
            out_r = self.fc_rot(feat.float())  # [B,9]
            pose = self.convert_pose_to_4x4(feat.size(0), out_r, out_t, feat.device)
            scale = torch.exp(out_s)

        return pose, scale

    def convert_pose_to_4x4(self, B, out_r, out_t, device):
        out_r = self.svd_orthogonalize(out_r)  # [N,3,3]
        pose = torch.zeros((B, 4, 4), device=device)
        pose[:, :3, :3] = out_r
        pose[:, :3, 3] = out_t
        pose[:, 3, 3] = 1.
        return pose

    def svd_orthogonalize(self, m):
        """Convert 9D representation to SO(3) using SVD orthogonalization.

        Args:
          m: [BATCH, 3, 3] 3x3 matrices.

        Returns:
          [BATCH, 3, 3] SO(3) rotation matrices.
        """
        if m.dim() < 3:
            m = m.reshape((-1, 3, 3))
        m_transpose = torch.transpose(torch.nn.functional.normalize(m, p=2, dim=-1), dim0=-1, dim1=-2)
        u, s, v = torch.svd(m_transpose)
        det = torch.det(torch.matmul(v, u.transpose(-2, -1)))
        # Check orientation reflection.
        r = torch.matmul(
            torch.cat([v[:, :, :-1], v[:, :, -1:] * det.view(-1, 1, 1)], dim=2),
            u.transpose(-2, -1)
        )
        return r
