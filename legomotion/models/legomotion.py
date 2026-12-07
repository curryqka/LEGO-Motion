# SPDX-License-Identifier: Apache-2.0
# Note: this module depends at runtime on AGPL-3.0-or-later primitives in
# legomotion.models.motionnet_blocks (derived from MERL MotionNet). See LICENSE.
"""LEGO-Motion model."""
import torch
import torch.nn as nn

from legomotion.models.motionnet_blocks import STPN, CellClassification, MotionPrediction, StateEstimation

HEIGHT_FEAT = 13
CAT_NUM = 5


class PreLNBlock(nn.Module):
    """Transformer block."""

    def __init__(self, dim, nheads, ffn_dim, is_cross=False, dropout=0.0):
        super().__init__()
        self.is_cross = is_cross
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, nheads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.ReLU(True), nn.Linear(ffn_dim, dim))
        self.norm_q = nn.LayerNorm(dim)

    def forward(self, x, kv=None):
        if self.is_cross:
            q = self.norm_q(x)
            k = self.norm1(kv)
            x = x + self.attn(q, k, k, need_weights=False)[0]
        else:
            y = self.norm1(x)
            x = x + self.attn(y, y, y, need_weights=False)[0]
        x = x + self.ffn(self.norm2(x))
        return x


class IaIE(nn.Module):
    """Interaction-Augmented Instance Encoder (IaIE)."""

    def __init__(self, dim=64, n_queries=256, scale=16, nheads=4, ffn_dim=256):
        super().__init__()
        self.query_embed = nn.Embedding(n_queries, dim)
        self.bev_down = nn.Sequential(
            nn.Conv2d(32, dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(dim), nn.ReLU(True),
            nn.AdaptiveAvgPool2d((scale, scale)),
        )
        self.blocks = nn.ModuleList([
            PreLNBlock(dim, nheads, ffn_dim, is_cross=False),
            PreLNBlock(dim, nheads, ffn_dim, is_cross=True),
        ])
        self.dim = dim

    def forward(self, bev):
        b = bev.size(0)
        q = self.query_embed.weight.unsqueeze(0).repeat(b, 1, 1)
        kv = self.bev_down(bev).flatten(2).permute(0, 2, 1)
        q = self.blocks[0](q)
        q = self.blocks[1](q, kv=kv)
        return q  # (B, N, D)


class IeBE(nn.Module):
    """Instance-Enhanced BEV Encoder (IeBE)."""

    def __init__(self, dim=64, nheads=4, ffn_dim=256):
        super().__init__()
        self.proj_bev = nn.Conv2d(32, dim, kernel_size=1)
        self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dim, dim, 1), nn.Sigmoid())
        self.ins_norm = nn.LayerNorm(dim)
        self.ins_self = nn.MultiheadAttention(dim, nheads, batch_first=True)
        self.phi_bev = nn.Linear(dim, dim)
        self.phi_ins = nn.Linear(dim, dim)
        self.late = PreLNBlock(dim, nheads, ffn_dim, is_cross=True)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.ReLU(True), nn.Linear(ffn_dim, dim))
        self.dim = dim

    def forward(self, bev, ins_feat):
        b, _, h, w = bev.shape
        bd = self.proj_bev(bev)                          # (B, D, H, W)
        f = bd * self.se(bd)
        flat = f.flatten(2).permute(0, 2, 1)             # (B, HW, D)

        ins = self.ins_norm(ins_feat)
        ins = ins + self.ins_self(ins, ins, ins, need_weights=False)[0]
        logits = torch.bmm(flat, ins.transpose(1, 2))    # (B, HW, N)
        gate = torch.sigmoid(logits.max(dim=-1).values)
        f_early = flat * gate.unsqueeze(-1)

        f_star = self.phi_bev(f_early)
        ins_star = self.phi_ins(ins)
        e = self.late(f_star, kv=ins_star)
        e = e + self.ffn(e)
        return e.permute(0, 2, 1).reshape(b, self.dim, h, w)  # (B, D, H, W)


class MaskHead(nn.Module):
    """Instance mask and class head."""

    def __init__(self, dim=64, num_classes=CAT_NUM + 1, ffn_dim=256):
        super().__init__()
        self.cls_head = nn.Sequential(nn.Linear(dim, ffn_dim), nn.ReLU(True), nn.Linear(ffn_dim, num_classes))

    def forward(self, ins_feat, bev_proj):
        masks = torch.einsum("bnd,bdhw->bnhw", ins_feat, bev_proj).flatten(2)  # (B, N, HW)
        return masks, self.cls_head(ins_feat)                                 # (B, N, Kc+1)


class MaskBroadcast(nn.Module):
    """Maps instance features back onto the BEV grid."""

    def __init__(self, dim, out_ch=32):
        super().__init__()
        self.proj = nn.Conv2d(dim, out_ch, kernel_size=1)

    def forward(self, masks, ins):
        b, n, hw = masks.shape
        side = int(hw ** 0.5)
        weight = masks.sigmoid().view(b, n, side, side)        # (B, N, H, W)
        feat = torch.einsum("bnhw,bnd->bdhw", weight, ins)     # (B, D, H, W)
        denom = weight.sum(dim=1, keepdim=True) + 1e-3
        return self.proj(feat / denom)


class LegoMotion(nn.Module):
    def __init__(self, out_seq_len=20, motion_category_num=2, height_feat_size=HEIGHT_FEAT,
                 dim=64, n_queries=256, bev_scale=16, nheads=4):
        super().__init__()
        self.out_seq_len = out_seq_len
        self.stpn = STPN(height_feat_size=height_feat_size)
        self.iaie = IaIE(dim=dim, n_queries=n_queries, scale=bev_scale, nheads=nheads)
        self.iebe = IeBE(dim=dim, nheads=nheads)
        self.to_grid = nn.Conv2d(dim, 32, kernel_size=1)
        self.mask_bcast = MaskBroadcast(dim)
        self.enh_gate = nn.Parameter(torch.zeros(1, 32, 1, 1))
        self.cell_classify = CellClassification()
        self.motion_pred = MotionPrediction(seq_len=out_seq_len)
        self.state_classify = StateEstimation(motion_category_num=motion_category_num)
        self.mask_head = MaskHead(dim=dim)

    def forward(self, bevs):
        """bevs: (B, T, H, W, C) voxelized past sweeps.

        Returns (disp (B*T_out, 2, H, W), cell classes (B, 5, H, W), motion state (B, 2, H, W),
        instance mask logits (B, N, H*W), instance class logits (B, N, Kc+1)).
        """
        bevs = bevs.permute(0, 1, 4, 2, 3)
        x = self.stpn(bevs)                                # (B, 32, H, W)
        x_ins = x.detach()
        ins = self.iaie(x_ins)                             # (B, N, D)
        e = self.iebe(x_ins, ins)                          # (B, D, H, W)
        masks, classes = self.mask_head(ins, self.iebe.proj_bev(x_ins))

        g = x + self.enh_gate * (self.to_grid(e) + self.mask_bcast(masks, ins))

        disp = self.motion_pred(g).reshape(-1, 2, g.size(-2), g.size(-1))
        return disp, self.cell_classify(g), self.state_classify(g), masks, classes
