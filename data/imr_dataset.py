import datetime
import logging
import math
import time
from pathlib import Path
import numpy as np
import torch
import twixtools
from utils.kspace import SCC, Radial, SCC_vct, espirit


def _read_siemens_data(filepath, device=torch.device("cpu"), slice_ind=0, slice_num=1):
    # Return: [nspoke, res, ncoil]
    out = list()
    for mdb in twixtools.read_twix(str(filepath))[-1]["mdb"][slice_ind::slice_num]:
        if mdb.is_image_scan():
            out.append(mdb.data)
    return torch.from_numpy(np.transpose(np.asarray(out), [0, 2, 1])).to(device)


def genarate_radial(radial_file: Path, fov, res, nt, spf, dangle, device):
    if radial_file.exists():
        return Radial.load(radial_file)
    else:
        radial = Radial(fov, res, dangle, device=device)
        radial.generate_trajectory_t2spro_continuous(nt, nt * spf, 0.0)
        radial.calculate_corresponding_dcf_kernel()
        radial.save(radial_file)
        return radial


def _process(
    filepath: Path,
    save_path: Path,
    slice_ind,
    slice_num,
    spf,
    ngap,
    cc_coil,
    device,
    save_truth_smap_path: Path = None,
    IMR_data_rootpath: Path = Path(r"/data/zz_group/zsj/IMR/"),
):
    dangle = torch.pi / ((math.sqrt(5) - 1) / 2 + 13)
    ksp_all = _read_siemens_data(filepath, device, slice_ind, slice_num)

    # compress coil
    vct = SCC_vct(ksp_all, cc_coil)
    ksp_all_cc = SCC(ksp_all, vct)

    # without smaps, calcaulate nufft for all data
    nspoke, res, coil = ksp_all_cc.shape
    fov = res // 2
    nt = nspoke // (spf * ngap)
    reorder1 = torch.arange(nt * spf * ngap).view(nt, spf * ngap)
    ksp_all_cc_tcsr = ksp_all_cc[reorder1].permute(0, 3, 1, 2).reshape(nt, coil, spf * ngap * res)

    # radial file
    radial_all_file = IMR_data_rootpath / f"tinyGA13_spf{spf}_ngap{ngap}_all.pth"
    radial_sub_file = IMR_data_rootpath / f"tinyGA13_spf{spf}_ngap{ngap}_sub.pth"

    radial_allsample = genarate_radial(radial_all_file, fov, res, nt, spf * ngap, dangle, device)
    ahead_recon_all_coils = list()
    for t in range(1, 10):
        ahead_recon_all_coils.append(radial_allsample.nufftadj_op(ksp_all_cc_tcsr[t : t + 1], t=t))

    smaps = espirit(sum(ahead_recon_all_coils).squeeze(), 6, 20, 0.01, device=device).permute(2, 0, 1).unsqueeze(0)

    # calcualte with cc & smap
    truth = list()
    for t in range(1, nt):
        truth.append(radial_allsample.nufftadj_op(ksp_all_cc_tcsr[t : t + 1], smaps=smaps, t=t).cpu())

    truth = torch.cat(truth, dim=0)
    scale = torch.quantile(truth.abs(), 0.99)

    # subsample relist
    reorder2 = torch.arange(0, nt * spf * ngap, ngap).view(nt, spf)
    ksp_sub_cc_tcsr = ksp_all_cc[reorder2].permute(0, 3, 1, 2).reshape(nt, coil, spf * res)

    radial_subsample = genarate_radial(radial_sub_file, fov, res, nt, spf, dangle * ngap, device)
    aty = list()
    for t in range(1, nt):
        aty.append(radial_subsample.nufftadj_op(ksp_sub_cc_tcsr[t : t + 1], smaps=smaps, t=t).cpu())

    aty = torch.cat(aty, dim=0)

    save_dict_truth_smap = {"truth": truth / scale, "smaps": smaps.cpu()}
    if save_truth_smap_path is not None:
        torch.save(save_dict_truth_smap, save_truth_smap_path / f"{filepath.parent.name}_{filepath.name[:-4]}.pth")

    torch.save(aty / scale, save_path / f"{filepath.parent.name}_{filepath.name[:-4]}.pth")

    logging.info(f"0.99 scale: {scale.item():.5f}; max: {(truth.abs().max() / scale):.5f}")
    return True


if __name__ == "__main__":
    # global setting
    IMR_data_rootpath = Path(r"/data/zz_group/zsj/IMR/")

    # setting
    cc_coil = 8
    device = torch.device("cuda:0")
    spf, ngap = (7, 66)
    # spf, ngap = (14, 33)
    # spf, ngap = (11, 42)

    mri_sequence_type, slice_ind, slice_num = ("FLASH", 0, 1)
    # mri_sequence_type, slice_ind, slice_num = ("RFspoil", 0, 1)
    # mri_sequence_type, slice_ind, slice_num = ("bSSFP", 0, 1)
    # mri_sequence_type, slice_ind, slice_num = ("CrossSlice", 0, 2)
    # mri_sequence_type, slice_ind, slice_num = ("CrossSlice", 1, 2)

    IMR_data_subpath = IMR_data_rootpath / mri_sequence_type
    save_truth_path = (
        IMR_data_subpath / f"truth_smaps_nsp_{spf * ngap}" if slice_num == 1 else IMR_data_subpath / f"truth_smaps_nsp_{spf * ngap}_slice_{slice_ind}"
    )
    save_truth_path.mkdir(parents=True, exist_ok=True)
    save_path = IMR_data_subpath / f"spf_{spf}_ngap_{ngap}" if slice_num == 1 else IMR_data_subpath / f"spf_{spf}_ngap_{ngap}_slice_{slice_ind}"
    save_path.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(filename=IMR_data_rootpath / "dataprocess.log", level=logging.INFO, format="%(asctime)s - %(message)s")
    logging.info(f"IMR data preprocess at time: {datetime.datetime.now().strftime('%y%m%d-%H%M%S')}")
    logging.info(f"{mri_sequence_type}: spf:{spf}; ngap:{ngap}; slice_ind:{slice_ind}; slice_num:{slice_num}")

    for sub_path in IMR_data_subpath.iterdir():
        if sub_path.is_dir() and sub_path.name.startswith("phantom"):
            for sub_filepath in sub_path.iterdir():
                t0 = time.time()
                if _process(
                    sub_filepath,
                    save_path,
                    slice_ind,
                    slice_num,
                    spf,
                    ngap,
                    cc_coil,
                    device,
                    save_truth_smap_path=save_truth_path,
                    IMR_data_rootpath=IMR_data_rootpath,
                ):
                    t1 = time.time()
                    logging.info(f"finish preprocess {sub_filepath.name:<64} use {t1 - t0:.2f} s")
