import torch
import torch.nn as nn
from model.ORConv2d import ORConv2d, DBB_BRANCH_LIST


class CRNN_typical(nn.Module):
    def __init__(self, hch, ker, pad, groups, is_multi_branch, component_types=DBB_BRANCH_LIST):
        super().__init__()

        assert ker // 2 == pad, "For typical CRNN, pad must be ker//2."
        assert ker % 2 == 1, "For typical CRNN, kernel size must be odd."
        self.hch = hch

        self.fconv1 = ORConv2d(2, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.tconv1 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.iconv1 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act1 = nn.ReLU()

        self.fconv2 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.iconv2 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act2 = nn.ReLU()

        self.fconv3 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.iconv3 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act3 = nn.ReLU()

        self.fconv4 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.iconv4 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act4 = nn.ReLU()

        self.fconv5 = ORConv2d(hch, 2, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)

    def forward(self, inp: torch.Tensor, thid: torch.Tensor, ihids: list[torch.Tensor]):
        x1 = self.act1(self.fconv1(inp) + self.tconv1(thid) + self.iconv1(ihids[0]))
        x2 = self.act2(self.fconv2(x1) + self.iconv2(ihids[1]))
        x3 = self.act3(self.fconv3(x2) + self.iconv3(ihids[2]))
        x4 = self.act4(self.fconv4(x3) + self.iconv4(ihids[3]))
        out = self.fconv5(x4)
        out = torch.complex(out[:, 0:1, :, :], out[:, 1:2, :, :])
        return out, x1, [x1, x2, x3, x4]

    def forward_bidirectional(self, inp: torch.Tensor, ihids: list[torch.Tensor]):
        b, t, c, sx, sy = inp.shape

        outputs_forward = []
        hidden = torch.zeros((b, self.hch, sx, sy), device=inp.device)
        for tind in range(t):
            hidden = self.act1(self.fconv1(inp[:, tind]) + self.tconv1(hidden) + self.iconv1(ihids[0][:, tind]))
            outputs_forward.append(hidden)
        outputs_forward = torch.stack(outputs_forward, dim=1)

        outputs_backward = []
        hidden = torch.zeros((b, self.hch, sx, sy), device=inp.device)
        for tind in range(t - 1, -1, -1):
            hidden = self.act1(self.fconv1(inp[:, tind]) + self.tconv1(hidden) + self.iconv1(ihids[0][:, tind]))
            outputs_backward.append(hidden)
        outputs_backward = torch.stack(outputs_backward[::-1], dim=1)
        x1 = outputs_forward + outputs_backward

        x2 = self.act2(self.fconv2(x1.view(b * t, self.hch, sx, sy)) + self.iconv2(ihids[1]))
        x3 = self.act3(self.fconv3(x2) + self.iconv3(ihids[2]))
        x4 = self.act4(self.fconv4(x3) + self.iconv4(ihids[3]))
        out = self.fconv5(x4).view(b, t, 2, sx, sy)
        out = torch.complex(out[:, :, 0:1, :, :], out[:, :, 1:2, :, :])
        return out, [x1, x2, x3, x4]


class CRNN_typical_Tonly(nn.Module):
    def __init__(self, hch, ker, pad, groups, is_multi_branch, component_types=DBB_BRANCH_LIST):
        super().__init__()

        assert ker // 2 == pad, "For typical CRNN, pad must be ker//2."
        assert ker % 2 == 1, "For typical CRNN, kernel size must be odd."
        self.hch = hch

        self.fconv1 = ORConv2d(2, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.tconv1 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act1 = nn.ReLU()

        self.fconv2 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act2 = nn.ReLU()

        self.fconv3 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act3 = nn.ReLU()

        self.fconv4 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act4 = nn.ReLU()

        self.fconv5 = ORConv2d(hch, 2, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)

    def forward(self, inp: torch.Tensor, thid: torch.Tensor, ihids: list[torch.Tensor] = None):
        x1 = self.act1(self.fconv1(inp) + self.tconv1(thid))
        x2 = self.act2(self.fconv2(x1))
        x3 = self.act3(self.fconv3(x2))
        x4 = self.act4(self.fconv4(x3))
        out = self.fconv5(x4)
        out = torch.complex(out[:, 0:1, :, :], out[:, 1:2, :, :])
        return out, x1, [x1, x2, x3, x4]

    def forward_bidirectional(self, inp: torch.Tensor, ihids: list[torch.Tensor]):
        b, t, c, sx, sy = inp.shape

        outputs_forward = []
        hidden = torch.zeros((b, self.hch, sx, sy), device=inp.device)
        for tind in range(t):
            hidden = self.act1(self.fconv1(inp[:, tind]) + self.tconv1(hidden))
            outputs_forward.append(hidden)
        outputs_forward = torch.stack(outputs_forward, dim=1)

        outputs_backward = []
        hidden = torch.zeros((b, self.hch, sx, sy), device=inp.device)
        for tind in range(t - 1, -1, -1):
            hidden = self.act1(self.fconv1(inp[:, tind]) + self.tconv1(hidden))
            outputs_backward.append(hidden)
        outputs_backward = torch.stack(outputs_backward[::-1], dim=1)
        x1 = outputs_forward + outputs_backward

        x2 = self.act2(self.fconv2(x1.view(b * t, self.hch, sx, sy)))
        x3 = self.act3(self.fconv3(x2))
        x4 = self.act4(self.fconv4(x3))
        out = self.fconv5(x4).view(b, t, 2, sx, sy)
        out = torch.complex(out[:, :, 0:1, :, :], out[:, :, 1:2, :, :])
        return out, [x1, x2, x3, x4]


class CRNN_MS(nn.Module):
    def __init__(self, hch, ker, pad, groups, is_multi_branch, component_types=DBB_BRANCH_LIST, mslist=[2, 4]):
        super().__init__()

        assert ker // 2 == pad, "For typical CRNN, pad must be ker//2."
        assert ker % 2 == 1, "For typical CRNN, kernel size must be odd."
        self.hch = hch

        self.fconv1 = ORConv2d(2, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.tconv1 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.iconv1 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act1 = nn.ReLU()

        self.fconv2 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.iconv2 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act2 = nn.ReLU()

        self.fconv3 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.fconv3_ms = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AvgPool2d(ms),
                    ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types),
                    nn.Upsample(scale_factor=ms, mode="bilinear", align_corners=False),
                )
                for ms in mslist
            ]
        )
        # self.fconv3_ms2 = nn.Sequential(
        #     nn.AvgPool2d(2),
        #     ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types),
        #     nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        # )
        # self.fconv3_ms4 = nn.Sequential(
        #     nn.AvgPool2d(4),
        #     ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types),
        #     nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
        # )
        self.iconv3 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act3 = nn.ReLU()

        self.fconv4 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.iconv4 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act4 = nn.ReLU()

        self.fconv5 = ORConv2d(hch, 2, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)

    def forward(self, inp: torch.Tensor, thid: torch.Tensor, ihids: list[torch.Tensor]):
        x1 = self.act1(self.fconv1(inp) + self.tconv1(thid) + self.iconv1(ihids[0]))
        x2 = self.act2(self.fconv2(x1) + self.iconv2(ihids[1]))
        tx3 = self.fconv3(x2) + self.iconv3(ihids[2])
        for msconv in self.fconv3_ms:
            tx3 = tx3 + msconv(x2)
        x3 = self.act3(tx3)
        x4 = self.act4(self.fconv4(x3) + self.iconv4(ihids[3]))
        out = self.fconv5(x4)
        out = torch.complex(out[:, 0:1, :, :], out[:, 1:2, :, :])
        return out, x1, [x1, x2, x3, x4]

    def forward_bidirectional(self, inp: torch.Tensor, ihids: list[torch.Tensor]):
        b, t, c, sx, sy = inp.shape

        outputs_forward = []
        hidden = torch.zeros((b, self.hch, sx, sy), device=inp.device)
        for tind in range(t):
            hidden = self.act1(self.fconv1(inp[:, tind]) + self.tconv1(hidden) + self.iconv1(ihids[0][:, tind]))
            outputs_forward.append(hidden)
        outputs_forward = torch.stack(outputs_forward, dim=1)

        outputs_backward = []
        hidden = torch.zeros((b, self.hch, sx, sy), device=inp.device)
        for tind in range(t - 1, -1, -1):
            hidden = self.act1(self.fconv1(inp[:, tind]) + self.tconv1(hidden) + self.iconv1(ihids[0][:, tind]))
            outputs_backward.append(hidden)
        outputs_backward = torch.stack(outputs_backward[::-1], dim=1)
        x1 = outputs_forward + outputs_backward

        x2 = self.act2(self.fconv2(x1.view(b * t, self.hch, sx, sy)) + self.iconv2(ihids[1]))
        tx3 = self.fconv3(x2) + self.iconv3(ihids[2])
        for msconv in self.fconv3_ms:
            tx3 = tx3 + msconv(x2)
        x3 = self.act3(tx3)
        # x3 = self.act3(self.fconv3(x2) + self.fconv3_ms2(x2) + self.fconv3_ms4(x2) + self.iconv3(ihids[2]))
        x4 = self.act4(self.fconv4(x3) + self.iconv4(ihids[3]))
        out = self.fconv5(x4).view(b, t, 2, sx, sy)
        out = torch.complex(out[:, :, 0:1, :, :], out[:, :, 1:2, :, :])
        return out, [x1, x2, x3, x4]


class CRNN_MS_Tonly(nn.Module):
    def __init__(self, hch, ker, pad, groups, is_multi_branch, component_types=DBB_BRANCH_LIST, mslist=[2, 4]):
        super().__init__()

        assert ker // 2 == pad, "For typical CRNN, pad must be ker//2."
        assert ker % 2 == 1, "For typical CRNN, kernel size must be odd."
        self.hch = hch

        self.fconv1 = ORConv2d(2, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.tconv1 = ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act1 = nn.ReLU()

        self.fconv2 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act2 = nn.ReLU()

        self.fconv3 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.fconv3_ms = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AvgPool2d(ms),
                    ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types),
                    nn.Upsample(scale_factor=ms, mode="bilinear", align_corners=False),
                )
                for ms in mslist
            ]
        )
        # self.fconv3_ms2 = nn.Sequential(
        #     nn.AvgPool2d(2),
        #     ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types),
        #     nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
        # )
        # self.fconv3_ms4 = nn.Sequential(
        #     nn.AvgPool2d(4),
        #     ORConv2d(hch, hch, ker, pad, groups, bias=False, is_multi_branch=is_multi_branch, component_types=component_types),
        #     nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
        # )
        self.act3 = nn.ReLU()

        self.fconv4 = ORConv2d(hch, hch, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)
        self.act4 = nn.ReLU()

        self.fconv5 = ORConv2d(hch, 2, ker, pad, groups, bias=True, is_multi_branch=is_multi_branch, component_types=component_types)

    def forward(self, inp: torch.Tensor, thid: torch.Tensor, ihids: list[torch.Tensor] = None):
        x1 = self.act1(self.fconv1(inp) + self.tconv1(thid))
        x2 = self.act2(self.fconv2(x1))
        tx3 = self.fconv3(x2)
        for msconv in self.fconv3_ms:
            tx3 = tx3 + msconv(x2)
        x3 = self.act3(tx3)
        # x3 = self.act3(self.fconv3(x2) + self.fconv3_ms2(x2) + self.fconv3_ms4(x2))
        x4 = self.act4(self.fconv4(x3))
        out = self.fconv5(x4)
        out = torch.complex(out[:, 0:1, :, :], out[:, 1:2, :, :])
        return out, x1, [x1, x2, x3, x4]

    def forward_bidirectional(self, inp: torch.Tensor, ihids: list[torch.Tensor]):
        b, t, c, sx, sy = inp.shape

        outputs_forward = []
        hidden = torch.zeros((b, self.hch, sx, sy), device=inp.device)
        for tind in range(t):
            hidden = self.act1(self.fconv1(inp[:, tind]) + self.tconv1(hidden))
            outputs_forward.append(hidden)
        outputs_forward = torch.stack(outputs_forward, dim=1)

        outputs_backward = []
        hidden = torch.zeros((b, self.hch, sx, sy), device=inp.device)
        for tind in range(t - 1, -1, -1):
            hidden = self.act1(self.fconv1(inp[:, tind]) + self.tconv1(hidden))
            outputs_backward.append(hidden)
        outputs_backward = torch.stack(outputs_backward[::-1], dim=1)
        x1 = outputs_forward + outputs_backward

        x2 = self.act2(self.fconv2(x1.view(b * t, self.hch, sx, sy)))
        tx3 = self.fconv3(x2)
        for msconv in self.fconv3_ms:
            tx3 = tx3 + msconv(x2)
        x3 = self.act3(tx3)
        # x3 = self.act3(self.fconv3(x2) + self.fconv3_ms2(x2) + self.fconv3_ms4(x2))
        x4 = self.act4(self.fconv4(x3))
        out = self.fconv5(x4).view(b, t, 2, sx, sy)
        out = torch.complex(out[:, :, 0:1, :, :], out[:, :, 1:2, :, :])
        return out, [x1, x2, x3, x4]
