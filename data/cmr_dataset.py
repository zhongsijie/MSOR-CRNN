import logging
import math
import time
import datetime
from pathlib import Path
import scipy.io as scio
import torch
from utils.kspace import SCC, Radial, SCC_vct, espirit


def _prepare_cmr_radial(nspf, ngap, interleave_step, delay, device):
    dangle = torch.pi / nspf
    initial_angle_range = ((torch.arange(ngap) * interleave_step) % ngap) * torch.pi / (nspf * ngap)

    radial = Radial(fov=208, res=416, dangle=dangle, delay=delay, device=device)
    radial.generate_trajectory_t2spro_shiftleave(nspokes_per_frame=nspf, initial_angle_range=initial_angle_range)
    radial.calculate_corresponding_dcf_kernel()
    return radial


def _load_data(filename, device):
    data = scio.loadmat(filename)["data"]
    return torch.tensor(data[0, :, 208:624, ..., 0] + 1j * data[0, :, 208:624, ..., 1], dtype=torch.complex64, device=device)


def _process(filename: Path, save_path: Path, nspf, interleave_step, delay, cc_coil, device, save_truth_smap_path: Path = None):
    ksp_all = _load_data(filename, device)
    radial_all = Radial(fov=208, res=416, dangle=torch.pi / 196, delay=delay, device=device)
    radial_all.generate_trajectory_t2spro_continuous(1, 196, 0.0)
    radial_all.calculate_corresponding_dcf_kernel()

    # compress coil
    vct = SCC_vct(ksp_all, cc_coil)
    ksp_all_cc_trsc = SCC(ksp_all, vct)

    # without smaps, calcaulate nufft for all data
    ksp_all_cc_tcsr = torch.permute(ksp_all_cc_trsc, [0, 3, 2, 1])  # [nt, res, nspoke, nc] -> [nt, nc, nspoke, res]
    ksp_all_cc = ksp_all_cc_tcsr.flatten(-2)  # -> [nt, nc, nspoke*res]

    recon_all_coils = list()
    for t in range(25):
        recon_all_coils.append(radial_all.nufftadj_op(ksp_all_cc[t : t + 1], t=0))

    # calculate smap with recon_all_coils
    smaps = espirit(sum(recon_all_coils).squeeze(), 6, 20, 0.01, device=device).permute(2, 0, 1).unsqueeze(0)

    # calcualte with cc & smap
    truth = list()
    for t in range(25):
        truth.append(radial_all.nufftadj_op(ksp_all_cc[t : t + 1], smaps=smaps, t=0).cpu())

    truth = torch.cat(truth, dim=0)
    scale = torch.quantile(truth.abs(), 0.99)

    # subsample relist
    nt, nc, nspoke, res = ksp_all_cc_tcsr.shape
    ngap = nspoke // nspf
    reorder1 = torch.arange(nspoke).view(nspf, ngap)[:, (torch.arange(ngap) * interleave_step) % ngap]
    reorder2 = torch.arange(math.lcm(nt, ngap))
    for r in range(math.lcm(nt, ngap)):
        reorder2[r] = (r % nt) * ngap + (r % ngap)

    ksp_sub_tcsr = ksp_all_cc_tcsr[:, :, reorder1, :].permute(0, 3, 1, 2, 4).reshape(nt * ngap, nc, nspf * res)[reorder2]

    # radial_subsample & subsample recon aty
    radial_subsample = _prepare_cmr_radial(nspf, ngap, interleave_step, delay, device)
    aty = list()
    for t in range(math.lcm(nt, ngap)):
        aty.append(radial_subsample.nufftadj_op(ksp_sub_tcsr[t : t + 1], smaps=smaps, t=(t % ngap)).cpu())

    aty = torch.cat(aty, dim=0)

    save_dict_truth_smap = {"truth": truth / scale, "smaps": smaps.cpu()}
    if save_truth_smap_path is not None:
        torch.save(save_dict_truth_smap, save_truth_smap_path / (filename.name[:-4] + ".pth"))

    save_dict_aty_kernel = {"aty": aty / scale, "kernel": radial_subsample.kernel.cpu()}
    torch.save(save_dict_aty_kernel, save_path / (filename.name[:-4] + ".pth"))

    logging.info(f"0.99 scale: {scale.item():.5f}; max: {(truth.abs().max() / scale):.5f}")
    return True


if __name__ == "__main__":
    # global setting
    CMR_data_rootpath = Path(r"/data/zz_group/zsj/MDCNN/")
    CMR_data_path = CMR_data_rootpath / "MDCNN"
    CMR_delay_info_file = CMR_data_rootpath / "delay_mdcnn_data.pth"

    # setting
    nspf = 14
    interleave_step = 5
    cc_coil = 8
    device = torch.device("cuda:1")

    # process
    save_truth_path = CMR_data_rootpath / "truth_smaps"
    save_truth_path.mkdir(parents=True, exist_ok=True)
    save_path = CMR_data_rootpath / f"spf{nspf}_cc{cc_coil}_delta{interleave_step}_nt{math.lcm(25, 196 // nspf)}"
    save_path.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(filename=CMR_data_rootpath / "dataprocess.log", level=logging.INFO, format="%(asctime)s - %(message)s")
    logging.info(f"CMR data preprocess at time: {datetime.datetime.now().strftime('%y%m%d-%H%M%S')}")

    delay_list = torch.load(CMR_delay_info_file)
    for filename in CMR_data_path.glob("*"):
        delay = delay_list[filename.name]
        t0 = time.time()
        if _process(filename, save_path, nspf, interleave_step, delay, cc_coil, device, save_truth_smap_path=save_truth_path):
            t1 = time.time()
            logging.info(f"finish preprocess {filename.name:<44} use {t1 - t0:.2f} s")
