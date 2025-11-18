import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

COMPONENT_REGISTRY = {}


def register_component(name):
    def _wrap(cls):
        COMPONENT_REGISTRY[name] = cls
        return cls

    return _wrap


def build_component(name, *args, **kwargs):
    if name not in COMPONENT_REGISTRY:
        raise ValueError(f"Component {name} not found in registry.")

    return COMPONENT_REGISTRY[name](*args, **kwargs)


class BaseComponent(nn.Module):
    def forward(self, x):
        raise NotImplementedError

    def get_equivalent_weight(self): ...


@register_component("Branch_1x1_kxk")
class Branch_1x1_kxk(BaseComponent):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, groups=1, requires_grad_gamma=True, gamma_init=0.25):
        super().__init__()

        assert kernel_size // 2 == padding, "Padding must be kernel_size // 2 for equivalent weight calculation."
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.groups = groups

        internal_channels = max(in_channels, out_channels)
        self.internal_channels = internal_channels

        self.conv_1x1 = nn.Conv2d(in_channels, internal_channels, 1, groups=groups, bias=False)
        self.conv_kxk = nn.Conv2d(internal_channels, out_channels, kernel_size, padding=padding, groups=groups, bias=False)
        self.gamma = nn.Parameter(torch.ones(out_channels, 1, 1, 1) * gamma_init, requires_grad=requires_grad_gamma)

        init.kaiming_uniform_(self.conv_1x1.weight, a=1.0)
        init.kaiming_uniform_(self.conv_kxk.weight, a=1.0)

    def init_weights(self):
        pass

    def forward(self, x):
        return self.conv_kxk(self.conv_1x1(x)) * self.gamma.view(1, -1, 1, 1)

    def get_equivalent_weight(self):
        return (
            (
                (
                    self.conv_kxk.weight.view(
                        self.groups, self.out_channels // self.groups, self.internal_channels // self.groups, self.kernel_size, self.kernel_size
                    ).unsqueeze(3)
                )
                * (self.conv_1x1.weight.view(self.groups, self.internal_channels // self.groups, self.in_channels // self.groups, 1, 1).unsqueeze(1))
            )
            .sum(2)
            .view(self.out_channels, self.in_channels // self.groups, self.kernel_size, self.kernel_size)
        ) * self.gamma


@register_component("Branch_1x1_avg")
class Branch_1x1_avg(BaseComponent):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, groups=1, requires_grad_gamma=True, gamma_init=0.25):
        super().__init__()

        assert kernel_size // 2 == padding, "Padding must be kernel_size // 2 for equivalent weight calculation."
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.groups = groups

        self.conv_1x1 = nn.Conv2d(in_channels, out_channels, 1, groups=groups, bias=False)
        self.avg = nn.AvgPool2d(kernel_size, 1, padding)
        weight_avg = torch.zeros((self.out_channels, self.out_channels // self.groups, self.kernel_size, self.kernel_size), dtype=torch.float32)
        weight_avg[torch.arange(self.out_channels), torch.tile(torch.arange(self.out_channels // self.groups), (self.groups,)), :, :] = (
            1.0 / self.kernel_size**2
        )
        self.register_buffer("weight_avg", weight_avg)
        self.gamma = nn.Parameter(torch.ones(out_channels, 1, 1, 1) * gamma_init, requires_grad=requires_grad_gamma)

        init.kaiming_uniform_(self.conv_1x1.weight, a=1.0)

    def init_weights(self):
        pass

    def forward(self, x):
        return self.avg(self.conv_1x1(x)) * self.gamma.view(1, -1, 1, 1)

    def get_equivalent_weight(self):
        return (
            (
                (
                    self.weight_avg.view(
                        self.groups, self.out_channels // self.groups, self.out_channels // self.groups, self.kernel_size, self.kernel_size
                    ).unsqueeze(3)
                )
                * (self.conv_1x1.weight.view(self.groups, self.out_channels // self.groups, self.in_channels // self.groups, 1, 1).unsqueeze(1))
            )
            .sum(2)
            .view(self.out_channels, self.in_channels // self.groups, self.kernel_size, self.kernel_size)
        ) * self.gamma


@register_component("Branch_kxk_residual")
class Branch_kxk_residual(BaseComponent):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, groups=1, requires_grad_gamma=True, gamma_init=0.25):
        super().__init__()

        assert kernel_size // 2 == padding, "Padding must be kernel_size // 2 for equivalent weight calculation."
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.groups = groups

        self.conv_kxk = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, groups=groups, bias=False)
        weight_res = torch.zeros((self.out_channels, self.in_channels // self.groups, self.kernel_size, self.kernel_size), dtype=torch.float32)
        weight_res[
            torch.arange(self.out_channels),
            torch.tile(torch.arange(self.in_channels // self.groups), (self.groups * self.out_channels // self.in_channels,)),
            padding,
            padding,
        ] = 1.0
        self.register_buffer("weight_res", weight_res)
        self.gamma = nn.Parameter(torch.ones(out_channels, 1, 1, 1) * gamma_init, requires_grad=requires_grad_gamma)

        init.kaiming_uniform_(self.conv_kxk.weight, a=1.0)

    def init_weights(self):
        pass

    def forward(self, x):
        return self.conv_kxk(x) * self.gamma.view(1, -1, 1, 1) + x

    def get_equivalent_weight(self):
        return self.conv_kxk.weight * self.gamma + self.weight_res


@register_component("Branch_kxk")
class Branch_kxk(BaseComponent):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, groups=1, requires_grad_gamma=True, gamma_init=0.25):
        super().__init__()

        assert kernel_size // 2 == padding, "Padding must be kernel_size // 2 for equivalent weight calculation."
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.groups = groups

        self.conv_kxk = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, groups=groups, bias=False)
        self.gamma = nn.Parameter(torch.ones(out_channels, 1, 1, 1) * gamma_init, requires_grad=requires_grad_gamma)

        init.kaiming_uniform_(self.conv_kxk.weight, a=1.0)

    def init_weights(self):
        pass

    def forward(self, x):
        return self.conv_kxk(x) * self.gamma.view(1, -1, 1, 1)

    def get_equivalent_weight(self):
        return self.conv_kxk.weight * self.gamma


@register_component("Branch_1x1")
class Branch_1x1(BaseComponent):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, groups=1, requires_grad_gamma=True, gamma_init=0.25):
        super().__init__()

        assert kernel_size // 2 == padding, "Padding must be kernel_size // 2 for equivalent weight calculation."
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.groups = groups

        self.conv_1x1 = nn.Conv2d(in_channels, out_channels, 1, groups=groups, bias=False)
        self.gamma = nn.Parameter(torch.ones(out_channels, 1, 1, 1) * gamma_init, requires_grad=requires_grad_gamma)

        init.kaiming_uniform_(self.conv_1x1.weight, a=1.0)

    def init_weights(self):
        pass

    def forward(self, x):
        return self.conv_1x1(x) * self.gamma.view(1, -1, 1, 1)

    def get_equivalent_weight(self):
        return F.pad(self.conv_1x1.weight * self.gamma, (self.padding, self.padding, self.padding, self.padding))


@register_component("Branch_1xk")
class Branch_1xk(BaseComponent):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, groups=1, requires_grad_gamma=True, gamma_init=0.25):
        super().__init__()

        assert kernel_size // 2 == padding, "Padding must be kernel_size // 2 for equivalent weight calculation."
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.groups = groups

        self.conv_1xk = nn.Conv2d(in_channels, out_channels, (1, kernel_size), 1, (0, padding), 1, groups, bias=False)
        self.gamma = nn.Parameter(torch.ones(out_channels, 1, 1, 1) * gamma_init, requires_grad=requires_grad_gamma)

        init.kaiming_uniform_(self.conv_1xk.weight, a=1.0)

    def init_weights(self):
        pass

    def forward(self, x):
        return self.conv_1xk(x) * self.gamma.view(1, -1, 1, 1)

    def get_equivalent_weight(self):
        return F.pad(self.conv_1xk.weight * self.gamma, (0, 0, self.padding, self.padding))


@register_component("Branch_kx1")
class Branch_kx1(BaseComponent):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, groups=1, requires_grad_gamma=True, gamma_init=0.25):
        super().__init__()

        assert kernel_size // 2 == padding, "Padding must be kernel_size // 2 for equivalent weight calculation."
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.groups = groups

        self.conv_kx1 = nn.Conv2d(in_channels, out_channels, (kernel_size, 1), 1, (padding, 0), 1, groups, bias=False)
        self.gamma = nn.Parameter(torch.ones(out_channels, 1, 1, 1) * gamma_init, requires_grad=requires_grad_gamma)

        init.kaiming_uniform_(self.conv_kx1.weight, a=1.0)

    def forward(self, x):
        return self.conv_kx1(x) * self.gamma.view(1, -1, 1, 1)

    def get_equivalent_weight(self):
        return F.pad(self.conv_kx1.weight * self.gamma, (self.padding, self.padding, 0, 0))


"""
Existed Branches:
    Branch_kxk_residual
    Branch_kxk
    Branch_1x1
    Branch_1x1_kxk
    Branch_1x1_avg
    Branch_1xk
    Branch_kx1
"""

FULL_BRANCH_LIST = ["Branch_kxk_residual", "Branch_kxk", "Branch_1x1", "Branch_1x1_kxk", "Branch_1x1_avg", "Branch_1xk", "Branch_kx1"]
DBB_BRANCH_LIST = ["Branch_1x1", "Branch_kxk", "Branch_1x1_kxk", "Branch_1x1_avg"]
VGG_BRANCH_LIST = ["Branch_kxk_residual", "Branch_1x1"]


class ORConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        padding=1,
        groups=1,
        bias=True,
        is_multi_branch=True,
        component_types=VGG_BRANCH_LIST,
        requires_grad_gamma=True,
    ):
        super(ORConv2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = padding
        self.groups = groups
        self.bias = bias

        if is_multi_branch:
            self.components = nn.ModuleList()
            for component_type in component_types:
                assert component_type in COMPONENT_REGISTRY, f"Component type {component_type} not recognized."
                if (component_type == "Branch_kxk_residual") and ((in_channels != out_channels) or (not bias)):
                    component_type = "Branch_kxk"
                self.components.append(
                    build_component(
                        component_type,
                        in_channels,
                        out_channels,
                        kernel_size,
                        padding,
                        groups,
                        requires_grad_gamma,
                        1.0 / len(component_types),
                    )
                )
            self.bias_data = nn.Parameter(torch.zeros(out_channels), requires_grad=True) if bias else None
        else:
            self.simple_conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, groups=groups, bias=bias)

        if is_multi_branch:
            self.forward = self.forward_train
        else:
            self.forward = self.forward_single_branch

    def _fuse_weights(self):
        weights = [comp.get_equivalent_weight() for comp in self.components]
        fused_weight = sum(weights)
        return fused_weight

    def convert_to_fused_single_branch(self):
        self.fused_conv = nn.Conv2d(self.in_channels, self.out_channels, self.kernel_size, padding=self.padding, groups=self.groups, bias=self.bias)
        self.fused_conv.weight.data = self._fuse_weights()
        if self.bias:
            self.fused_conv.bias.data = self.bias_data

        self.forward = self.forward_fused
        # del self.components
        # self.components = None

    def forward_train(self, x):
        weight = self._fuse_weights()
        return F.conv2d(x, weight, self.bias_data, padding=self.padding, groups=self.groups)

    def forward_single_branch(self, x):
        return self.simple_conv(x)

    def forward_fused(self, x):
        return self.fused_conv(x)

    def forward_by_branch(self, x):
        return sum(comp(x) for comp in self.components) + (self.bias_data.view(1, -1, 1, 1) if self.bias else 0)


if __name__ == "__main__":
    kernel_size = 5
    groups = 1
    x = torch.randn(1, 32, 128, 128)

    # Testing Branches
    for test_model in FULL_BRANCH_LIST:
        module = build_component(test_model, 32, 32, kernel_size=kernel_size, padding=kernel_size // 2, groups=groups, gamma_init=1.0 / len(FULL_BRANCH_LIST))
        # module = COMPONENT_REGISTRY[test_model](32, 32, kernel_size=kernel_size, padding=kernel_size // 2, groups=groups)
        y = module(x)
        conv2 = nn.Conv2d(32, 32, kernel_size, padding=kernel_size // 2, groups=groups, bias=False)
        conv2.weight.data = module.get_equivalent_weight()
        y2 = conv2(x)
        print(f"\nTesting {test_model:<20} ", torch.sum((y - y2) ** 2).item())

    # Testing ORConv2d
    orconv = ORConv2d(32, 32, kernel_size=3, padding=1, is_multi_branch=True, component_types=FULL_BRANCH_LIST)
    y = orconv.forward_by_branch(x)
    y2 = orconv.forward_train(x)
    print("\nTesting ORConv2d Multi-branch ", torch.mean(((y - y2) / y) ** 2).item())
