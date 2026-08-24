import torch
import torch.nn as nn

# data dimensions
# [Ba]
# input: (batch_size, num_channels, height, width)
# output: (batch_size, num_channels, height, width)


class MAE_weighted(nn.Module):
    def __init__(self, total_length=10, intro_length=0, crop=0, tdim: int = 0, device=torch.device("cpu")):
        super().__init__()
        self.temporal_weight = weight_exp_decay(total_length, decay_length=intro_length, exp_rate=1.5, device=device)
        self.crop = crop
        self.tdim = tdim

    def forward(self, pred, target):
        if self.crop > 0:
            pred = pred[..., self.crop : -self.crop, self.crop : -self.crop]
            target = target[..., self.crop : -self.crop, self.crop : -self.crop]
        pred = pred.abs()
        target = target.abs()
        
        mean_dims = [i for i in range(pred.ndim) if i != self.tdim]
        return torch.mean(torch.mean(torch.abs(pred - target), dim=mean_dims) * self.temporal_weight)


class MAE(nn.Module):
    def __init__(self, dim="xy"):
        super().__init__()
        self.dim = dim

    def forward(self, pred, target):
        if self.dim == "xy":
            return torch.mean((pred - target) ** 2, dim=[-2, -1])
        elif self.dim == "all":
            return torch.mean((pred - target) ** 2)


class PSNR(nn.Module):
    def __init__(self, max_intensity=1.0, dim="xy"):
        super().__init__()
        self.max_intensity_2 = max_intensity**2
        self.dim = dim

    def forward(self, preds, targets):
        if self.dim == "xy":
            return 10.0 * torch.log10(self.max_intensity_2 / torch.mean((preds - targets) ** 2, dim=[-2, -1]))
        elif self.dim == "all":
            return 10.0 * torch.mean(torch.log10(self.max_intensity_2 / torch.mean((preds - targets) ** 2, dim=[-2, -1])))


class SSIM(nn.Module):
    def __init__(self, max_intensity=1.0, device=torch.device("cpu"), dim="xy"):
        super().__init__()
        self.max_intensity = max_intensity
        self.C1 = (0.01 * max_intensity) ** 2
        self.C2 = (0.03 * max_intensity) ** 2
        self.gaussian_kernel = self._generate_2d_gaussian_kernel().to(device)
        self.dim = dim

    def _gaussian(self, window_size, sigma):
        gauss = torch.exp(-((torch.arange(window_size) - (window_size - 1) / 2) ** 2) / (2 * sigma**2))
        return gauss / gauss.sum()

    def _generate_2d_gaussian_kernel(self):
        kernel = self._gaussian(11, 1.5)
        kernel_2d = torch.outer(kernel, kernel)
        conv2d = torch.nn.Conv2d(1, 1, (11, 11), stride=1, padding=(5, 5), bias=False, padding_mode="replicate")
        conv2d.weight.requires_grad = False
        conv2d.weight.data.copy_(kernel_2d.view(1, 1, 11, 11))
        return conv2d

    def forward(self, pred, target):
        height, width = pred.shape[-2:]
        preds = pred.reshape(-1, 1, height, width)
        targets = target.reshape(-1, 1, height, width)

        mu1 = self.gaussian_kernel(preds)
        mu2 = self.gaussian_kernel(targets)

        mu1_sq = mu1**2
        mu2_sq = mu2**2
        sigma1_sq = self.gaussian_kernel(preds**2) - mu1_sq
        sigma2_sq = self.gaussian_kernel(targets**2) - mu2_sq

        mu1_mu2 = mu1 * mu2
        sigma12 = self.gaussian_kernel(preds * targets) - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + self.C1) * (2 * sigma12 + self.C2)) / ((mu1_sq + mu2_sq + self.C1) * (sigma1_sq + sigma2_sq + self.C2))
        if self.dim == "xy":
            return torch.mean(ssim_map, dim=[-2, -1]).view(*pred.shape[:-2])
        elif self.dim == "all":
            return torch.mean(ssim_map)


class HFEN(nn.Module):
    def __init__(self, device=torch.device("cpu"), dim="xy"):
        super().__init__()
        self.log_kernel = self._generate_log_kernel().to(device)
        self.dim = dim

    def _generate_log_kernel(self):
        kernel_size = 15
        sigma = 1.5
        padding = kernel_size // 2
        # LoG filter kernel
        ax = torch.arange(kernel_size) - padding
        xx, yy = torch.meshgrid(ax, ax, indexing="xy")
        norm2 = xx**2 + yy**2
        log_kernel = ((norm2 - 2 * (sigma**2)) / (sigma**4)) * torch.exp(-norm2 / (2 * sigma**2))
        log_kernel -= log_kernel.mean()
        conv = torch.nn.Conv2d(1, 1, kernel_size, padding=padding, bias=False)
        conv.weight.requires_grad = False
        conv.weight.data.copy_(log_kernel.view(1, 1, kernel_size, kernel_size))
        return conv

    def forward(self, preds, targets):
        height, width = preds.shape[-2:]
        error_map = (preds - targets).reshape(-1, 1, height, width)
        error_map_log_norm = torch.norm(self.log_kernel(error_map), dim=[-2, -1])
        if self.dim == "xy":
            return error_map_log_norm.view(*preds.shape[:-2])
        elif self.dim == "all":
            return torch.mean(error_map_log_norm)


def weight_exp_decay(total_length, decay_length, exp_rate, device=torch.device("cpu")):
    return torch.exp(torch.cat([torch.arange(-decay_length, 0) * exp_rate, torch.zeros(total_length - decay_length)])).to(device)


class Metrics(nn.Module):
    def __init__(self, device, crop=0, tdim=1, dim="xy"):
        super().__init__()
        self.crop = crop
        self.tdim = tdim
        self.mae, self.maefunc = list(), MAE(dim=dim)
        self.psnr, self.psnrfunc = list(), PSNR(dim=dim)
        self.ssim, self.ssimfunc = list(), SSIM(device=device, dim=dim)
        self.hfen, self.hfenfunc = list(), HFEN(device=device, dim=dim)
        self.dtmae = list()

    def append(self, pred, target):
        if self.crop > 0:
            pred = pred[..., self.crop : -self.crop, self.crop : -self.crop]
            target = target[..., self.crop : -self.crop, self.crop : -self.crop]
        pred = pred.abs()
        target = target.abs()

        self.mae.append(self.maefunc(pred, target).cpu())
        self.psnr.append(self.psnrfunc(pred, target).cpu())
        self.ssim.append(self.ssimfunc(pred, target).cpu())
        self.hfen.append(self.hfenfunc(pred, target).cpu())
        self.dtmae.append(self.maefunc(torch.diff(pred, dim=self.tdim), torch.diff(target, dim=self.tdim)).cpu())

    def cat_batch(self):
        if isinstance(self.mae, list):
            self.mae = torch.cat(self.mae, 0)
            self.psnr = torch.cat(self.psnr, 0)
            self.ssim = torch.cat(self.ssim, 0)
            self.hfen = torch.cat(self.hfen, 0)
            self.dtmae = torch.cat(self.dtmae, 0)

    def average(self):
        self.cat_batch()
        return (
            torch.mean(self.mae).item(),
            torch.mean(self.psnr).item(),
            torch.mean(self.ssim).item(),
            torch.mean(self.hfen).item(),
            torch.mean(self.dtmae).item(),
        )

    def clean_lists(self):
        self.mae, self.psnr, self.ssim, self.hfen, self.dtmae = (list(), list(), list(), list(), list())

    def save(self, filepath):
        torch.save([self.mae, self.psnr, self.ssim, self.hfen, self.dtmae], filepath)

    @classmethod
    def load(filepath):
        return torch.load(filepath, map_location=torch.device("cpu"))
