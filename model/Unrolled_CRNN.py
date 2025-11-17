import torch
import torch.nn as nn
from model.CRNNblocks import CRNN_typical, CRNN_typical_Tonly, CRNN_MS, CRNN_MS_Tonly
from utils.kspace import DataConsistency


class Unrolled_CRNN_typical(nn.Module):
    def __init__(self, sharetype, num_blocks, hch, ker, pad, groups, is_multi_branch, component_types, multi_scale=None):
        super().__init__()
        self.num_blocks = num_blocks
        self.hch = hch

        self.dcs = nn.ModuleList([DataConsistency() for _ in range(num_blocks)])

        if multi_scale is None:
            if sharetype == "share_all_iterations":
                net = CRNN_typical(hch, ker, pad, groups, is_multi_branch, component_types)
                self.nets = nn.ModuleList([net for _ in range(num_blocks)])
            elif sharetype == "share_iterations_except_first":
                net = CRNN_typical(hch, ker, pad, groups, is_multi_branch, component_types)
                self.nets = nn.ModuleList([CRNN_typical_Tonly(hch, ker, pad, groups, is_multi_branch, component_types)] + [net for _ in range(num_blocks - 1)])
            elif sharetype == "no_share":
                self.nets = nn.ModuleList([CRNN_typical(hch, ker, pad, groups, is_multi_branch, component_types) for _ in range(num_blocks)])
            else:
                raise ValueError(f"Unknown sharetype: {sharetype}")
        elif (multi_scale == [2]) or (multi_scale == [2, 4]):
            if sharetype == "share_all_iterations":
                net = CRNN_MS(hch, ker, pad, groups, is_multi_branch, component_types, mslist=multi_scale)
                self.nets = nn.ModuleList([net for _ in range(num_blocks)])
            elif sharetype == "share_iterations_except_first":
                net = CRNN_MS(hch, ker, pad, groups, is_multi_branch, component_types, mslist=multi_scale)
                self.nets = nn.ModuleList(
                    [CRNN_MS_Tonly(hch, ker, pad, groups, is_multi_branch, component_types, mslist=multi_scale)] + [net for _ in range(num_blocks - 1)]
                )
            elif sharetype == "no_share":
                self.nets = nn.ModuleList([CRNN_MS(hch, ker, pad, groups, is_multi_branch, component_types, mslist=multi_scale) for _ in range(num_blocks)])
            else:
                raise ValueError(f"Unknown sharetype: {sharetype}")
        else:
            raise ValueError("Unknown multi_scale.")

    def forward(self, inp: torch.Tensor, toep_op):
        b, t, _, sx, sy = inp.shape
        thids = [torch.zeros((b, self.hch, sx, sy), device=inp.device) for _ in range(self.num_blocks)]

        outputs = []
        for tind in range(t):
            x = inp[:, tind]
            ihids = [torch.zeros((b, self.hch, sx, sy), device=inp.device) for _ in range(4)]
            for dc, net, iid in zip(self.dcs, self.nets, range(self.num_blocks)):
                # dc: complex -> float
                # net: float -> complex
                x = dc(x, inp[:, tind], toep_op, tind)
                x, thids[iid], ihids = net(x, thids[iid], ihids)
            outputs.append(x)
        out = torch.stack(outputs, dim=1)
        return out

    def forward_bidirectional(self, inp: torch.Tensor, toep_op):
        b, t, _, sx, sy = inp.shape
        ihids = [torch.zeros((b, t, self.hch, sx, sy), device=inp.device)] + [torch.zeros((b * t, self.hch, sx, sy), device=inp.device) for _ in range(3)]

        x = inp
        for dc, net in zip(self.dcs, self.nets):
            x = dc.forward_bidirectional(x, inp, toep_op)
            x, ihids = net.forward_bidirectional(x, ihids)
        return x
