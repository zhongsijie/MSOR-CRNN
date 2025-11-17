import torch
import torch.nn as nn
import torchkbnufft as tkbn
import math


def fft2(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


def ifft2(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(torch.fft.ifft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho"), dim=(-2, -1))


class Radial:
    def __init__(self, fov, res, dangle, delay=(0.0, 0.0, 0.0), device=torch.device("cpu")):
        self.fov = fov
        self.res = res
        self.dangle = dangle
        self.scale = 16 / res / res
        self.dx, self.dy, self.dxy = delay

        self.im_size = (fov, fov)
        self.grid_size = (res, res)
        self.device = device
        self.toep_kb = tkbn.ToepNufft()
        self.nufft_kb = tkbn.KbNufft(im_size=self.im_size, grid_size=self.grid_size, device=device)
        self.adjoint_kb = tkbn.KbNufftAdjoint(im_size=self.im_size, grid_size=self.grid_size, device=device)

        # self.ktraj: [time, 2, spokes*res] float
        # self.dcf: [time, 1, spokes*res] complex
        # self.kernel: [time, 2*fov] complex

    def generate_trajectory_t2spro_shiftleave(self, nspokes_per_frame, initial_angle_range: torch.tensor):
        ktraj = list()
        for initial_angle in initial_angle_range:
            angle_list = torch.arange(nspokes_per_frame, device=self.device).unsqueeze(1) * self.dangle + initial_angle
            k = torch.arange(-self.res / 2, self.res / 2, device=self.device).unsqueeze(0)
            sin_component = torch.matmul(torch.sin(angle_list), k + self.dy)
            cos_component = torch.matmul(torch.cos(angle_list), k + self.dx)
            x = (sin_component + self.dxy * torch.cos(angle_list)).flatten()
            y = (cos_component + self.dxy * torch.sin(angle_list)).flatten()
            ktraj.append(torch.stack((x, y), axis=0) / self.res * torch.pi * 2)  # [2, spokes*res]

        self.ktraj = torch.stack(ktraj, axis=0).type(torch.float32)
        return True

    def generate_trajectory_t2spro_continuous(self, nt, nspokes, initial_angle):
        assert nspokes % nt == 0, "nspokes should be multiple of nt."

        angle_list = torch.arange(0, nspokes, device=self.device) * self.dangle + initial_angle
        angle_list = angle_list.view(nt, -1, 1)
        k = torch.arange(-self.res / 2, self.res / 2, device=self.device).unsqueeze(0)

        sin_component = torch.matmul(torch.sin(angle_list), k + self.dy)
        cos_component = torch.matmul(torch.cos(angle_list), k + self.dx)
        x = (sin_component + self.dxy * torch.cos(angle_list)).flatten(1)
        y = (cos_component + self.dxy * torch.sin(angle_list)).flatten(1)
        ktraj = torch.stack((x, y), axis=1) / self.res * torch.pi * 2  # [t, 2, spokes*res]
        self.ktraj = ktraj.type(torch.float32)
        return True

    def calculate_corresponding_dcf_kernel(self):
        self.dcf = tkbn.calc_density_compensation_function(self.ktraj, im_size=self.im_size, grid_size=self.grid_size)
        self.kernel = tkbn.calc_toeplitz_kernel(self.ktraj, self.im_size, self.dcf).unsqueeze(1)
        return True

    def nufft_op(self, x4d: torch.Tensor, smaps: torch.Tensor = None, t=0):
        # x4d: [batch, 1, fov, fov] complex
        # smaps: [batch, coil, fov, fov] complex
        # return: [batch, coil, spokes*res] complex
        kdata = self.nufft_kb(x4d, self.ktraj[t : t + 1], smaps=smaps)
        return kdata

    def nufftadj_op(self, kdata: torch.Tensor, smaps: torch.Tensor = None, t=0):
        # kdata: [batch, coil, spokes*res] complex
        # smaps: [batch, coil, fov, fov] complex
        # return: [batch, 1, fov, fov] complex
        x4d_coil = self.adjoint_kb(kdata * self.dcf[t : t + 1], self.ktraj[t : t + 1], smaps=smaps) * self.scale
        return x4d_coil

    def toeplitz_op(self, x4d: torch.Tensor, smaps: torch.Tensor = None, t=0):
        # x4d: [batch, 1, fov, fov] complex
        # smaps: [batch, coil, fov, fov] complex
        # return: [batch, 1, fov, fov] complex
        x4d_rec = self.toep_kb(x4d, self.kernel[t : t + 1], smaps) * self.scale
        return x4d_rec

    def save(self, filepath, keep_device=False):
        torch.save(
            {
                "fov": self.fov,
                "res": self.res,
                "dangle": self.dangle,
                "delay": (self.dx, self.dy, self.dxy),
                "device": str(self.device) if keep_device else "CPU",
                "ktraj": getattr(self, "ktraj", None).detach().cpu() if hasattr(self, "ktraj") else None,
                "dcf": getattr(self, "dcf", None).detach().cpu() if hasattr(self, "dcf") else None,
                "kernel": getattr(self, "kernel", None).detach().cpu() if hasattr(self, "kernel") else None,
            },
            filepath,
        )

    @classmethod
    def load(cls, filepath):
        state = torch.load(filepath, map_location="cpu")
        device = torch.device(state.get("device", "cpu"))
        obj = cls(fov=state["fov"], res=state["res"], dangle=state["dangle"], delay=state.get("delay", (0, 0, 0)), device=device)
        for name in ["ktraj", "dcf", "kernel"]:
            if state.get(name) is not None:
                setattr(obj, name, state[name].to(device))
        return obj

    def to(self, device):
        for attr_name in ["ktraj", "dcf", "kernel"]:
            if hasattr(self, attr_name):
                attr_value = getattr(self, attr_name)
                if attr_value is not None:
                    setattr(self, attr_name, attr_value.to(device))


class TOEP(nn.Module):
    """
    use to calculate image x to iamge A_T @ A @ x, for data consistency
    smap, and toeplitz kernel shoude be given in __init__
    because this class is used for training, test, and check,
    batch dimension is needed.

    kernel: [batch, nt, 1, 2*fov, 2*fov]
    smaps: [batch, coil, fov, fov]
    """

    def __init__(self, kernel: torch.Tensor, smaps: torch.Tensor):
        super().__init__()
        self.toep_ob = tkbn.ToepNufft()
        self.kernel = kernel
        self.smaps = smaps

        # batch, nt, 1, res, res = kernel.shape
        res = kernel.shape[-1]
        self.scale = 16 / res / res

    def forward(self, x4d_complex: torch.Tensor, t) -> torch.Tensor:
        # input: [batch, 1, fov, fov] complex + time index
        # return: [batch, 1, fov, fov] complex
        return self.toep_ob(x4d_complex, self.kernel[:, t], self.smaps) * self.scale

    def forward_group(self, x5d_complex: torch.Tensor) -> torch.Tensor:
        # input: [batch, time, 1, fov, fov] complex
        # return: [batch, time, 1, fov, fov] complex
        b = x5d_complex.shape[0]
        rec = torch.zeros_like(x5d_complex)
        for bind in range(b):
            rec[bind] = self.toep_ob(x5d_complex[bind], self.kernel[bind], self.smaps[bind : bind + 1]) * self.scale
        return rec


class DataConsistency(nn.Module):
    # DC: complex -> float (refine net: float -> complex)
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor([0.1]), requires_grad=True)

    def forward(self, x4d_complex: torch.Tensor, aty: torch.Tensor, toep_op: TOEP, t) -> torch.Tensor:
        # input: [batch, 1, sx, sy] complex + time index
        # aty: [batch, 1, sx, sy] complex
        # return: [batch, 2, sx, sy] float
        rec = x4d_complex + self.weight * (aty - toep_op(x4d_complex, t))
        return torch.cat((rec.real, rec.imag), 1)

    def forward_bidirectional(self, x5d_complex: torch.Tensor, x0: torch.Tensor, toep_op: TOEP) -> torch.Tensor:
        # input: [batch, time, 1, sx, sy] complex
        # aty: [batch, time, 1, sx, sy] complex
        # return: [batch, time, 2, sx, sy] float
        rec = x5d_complex + self.weight * (x0 - toep_op.forward_group(x5d_complex))
        return torch.cat((rec.real, rec.imag), 2)


def SCC_vct(ksp, cc_coil) -> torch.Tensor:
    # Input: [..., coil]
    # return [coil, cc_coil]
    coil = ksp.shape[-1]
    _, _, VH = torch.linalg.svd(ksp.reshape(-1, coil).cpu(), full_matrices=False)
    return (VH.H)[:, :cc_coil].to(ksp.device)


def SCC(ksp, vct) -> torch.Tensor:
    # Input: [..., coil]
    # vct: [coil, cc_coil]
    # return [..., cc_coil]
    return ksp @ vct


def espirit(img: torch.Tensor, kernel: int, calib: int, rank_thresh: float, coil_thresh=0.0, device=torch.device("cpu")):
    """
    Compute ESPIRiT sensitivity maps.
    Ref: "ESPIRiT—an eigenvalue approach to autocalibrating parallel MRI: Where SENSE meets GRAPPA", Uecker et. all

    Parameters:
    - img: Input image tensor [nc, x, y]
    - kernel: Size of the kernel window
    - calib: Size of the calibration region
    - rank_thresh: Threshold for singular values in SVD
    - coil_thresh: Threshold for coil sensitivity
    - device: Device for computation (default: CPU)

    Returns:
    - Sensitivity maps [nx, ny, nc, nc]
    """
    _, nx, ny = img.shape
    ksp = fft2(img)  # Fourier transform to k-space

    # Extract calibration region
    cslx = slice(nx // 2 - calib // 2, nx // 2 + calib // 2)
    csly = slice(ny // 2 - calib // 2, ny // 2 + calib // 2)
    C = ksp[..., cslx, csly].to(device)

    # Unfold calibration data into patches
    C_unfolded = C.unfold(1, kernel, 1).unfold(2, kernel, 1).permute(1, 2, 3, 4, 0)
    cx, cy, _, _, nc = C_unfolded.shape
    A = C_unfolded.reshape(cx * cy, kernel * kernel * nc)

    """
    For complex datatype, performance of 'torch.linalg.svd' is different on CPU and GPU, so is 'torch.linalg.eigh'.
    On CPU, the phase is acceessable, but on GPU, the phase is in chaos.
    As the implementation is differnt, we will use CPU for SVD and Eigh.
    """
    _, S, VH = torch.linalg.svd(A.cpu(), full_matrices=False)
    V = VH.to(device).conj().T
    n = torch.sum(S >= rank_thresh * S[0])
    V = V[:, :n]

    # Prepare kernels
    kslx = slice(nx // 2 - kernel // 2, nx // 2 + kernel // 2)
    ksly = slice(ny // 2 - kernel // 2, ny // 2 + kernel // 2)
    kernels = torch.zeros((nx, ny, nc, n), dtype=torch.complex64, device=device)
    kernels[kslx, ksly] = V.reshape(kernel, kernel, nc, n)

    # Transform kernels back to image space
    scaling = kernel / math.sqrt(nx * ny)
    kerimg = (ifft2(kernels.permute(2, 3, 0, 1).conj()) * scaling).permute(2, 3, 0, 1)
    G = kerimg.reshape(nx * ny, nc, n)

    # Compute sensitivity maps
    # U, S, _ = torch.linalg.svd(G.cpu(), full_matrices=False)
    # Use eigh for better performance on symmetric matrices
    eigvals, eigvecs = torch.linalg.eigh(torch.matmul(G.cpu(), G.cpu().conj().transpose(-1, -2)))
    idx = torch.argsort(eigvals, dim=-1, descending=True)
    eigvals_sortedc = torch.gather(eigvals, dim=1, index=idx)
    idx_expandedc = idx.unsqueeze(-2).expand(-1, eigvecs.shape[1], -1)
    eigvecs_sortedc = torch.gather(eigvecs, dim=-1, index=idx_expandedc)

    smaps = torch.zeros_like(eigvecs_sortedc)
    mask_ind = torch.where(eigvals_sortedc.abs() > coil_thresh)
    smaps[mask_ind[0], :, mask_ind[1]] = eigvecs_sortedc[mask_ind[0], :, mask_ind[1]]
    smaps = smaps.reshape(nx, ny, nc, nc).to(device)
    return smaps[..., 0]
