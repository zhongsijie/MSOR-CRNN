import random
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from utils.kspace import Radial


class BaseMRIDataset(Dataset):
    def __init__(
        self,
        truth_smap_datapath: Path,
        aty_kernel_datapath: Path,  # only aty; or dict for aty & kernel
        support_info_path: Path = None,  # optional for kernel
        data_usage="train",
        data_split_indicator=42,
        fragment_length=20,
        fragment_num=4,
        random_seed=None,
    ):
        super().__init__()

        self.truth_smap_datapath = truth_smap_datapath
        self.aty_kernel_datapath = aty_kernel_datapath
        self.support_info_path = support_info_path

        self.data_usage = data_usage
        self.data_split_indicator = data_split_indicator  # indicator is seed in CMR, phantom index in IMR
        self.fragment_length = fragment_length
        self.fragment_num = fragment_num
        self.random_seed = random_seed

        self._get_data_info()
        self._sequence_segment()

    def _get_data_info(self):
        raise NotImplementedError

    def _sequence_segment(self):
        len_noseq = self.full_sequence_length - self.fragment_length
        base_size = len_noseq // self.fragment_num
        remainder = len_noseq % self.fragment_num
        segment_sizes = [base_size + (1 if i <= remainder else 0) for i in range(self.fragment_num)]
        self.segments = []
        start = 0
        for segment_size in segment_sizes:
            end = start + segment_size - 1
            self.segments.append((start, end))
            start = end + 1
        return True

    def __len__(self):
        return len(self.data) * self.fragment_num

    def __getitem__(self, index):
        datind = index // self.fragment_num
        inind = index % self.fragment_num
        istart, iend = self.segments[inind]

        if self.random_seed is not None:
            random.seed(self.random_seed + index)

        random_start = random.randint(istart, iend)
        fragment_slice = slice(random_start, random_start + self.fragment_length)
        return self._get_slice_data(datind, fragment_slice)

    def _get_slice_data(self, index, fragment_slice):
        item = self.data[index]
        return (
            item["truth"][fragment_slice],
            item["aty"][fragment_slice],
            item["kernel"][fragment_slice],
            item["smaps"].squeeze(0),
        )


class CMRDataset(BaseMRIDataset):
    def _get_data_info(self):
        all_files = sorted(self.aty_kernel_datapath.rglob("*.pth"), key=lambda x: x.name)
        rng = random.Random(self.data_split_indicator)
        rng.shuffle(all_files)

        # n_train = int(len(all_files) * train_ratio)
        n_train = 84  # traiin 84, test 14, total 98
        if self.data_usage == "train":
            used_files = all_files[:n_train]
        elif self.data_usage == "test":
            used_files = all_files[n_train:]
        else:
            raise ValueError(f"Unknown split type: {self.data_usage}")

        self.data = list()
        for file in used_files:
            data = dict()
            aty_kernel = torch.load(self.aty_kernel_datapath / file.name)
            truth_smap = torch.load(self.truth_smap_datapath / file.name)
            data["aty"] = aty_kernel["aty"]
            data["smaps"] = truth_smap["smaps"]
            data["truth"] = truth_smap["truth"].repeat(len(aty_kernel["aty"]) // len(truth_smap["truth"]), 1, 1, 1)
            data["kernel"] = aty_kernel["kernel"].repeat(len(aty_kernel["aty"]) // len(aty_kernel["kernel"]), 1, 1, 1)
            self.data.append(data)

        self.full_sequence_length = len(self.data[0]["truth"])
        if self.fragment_length == -1:
            self.fragment_length = self.full_sequence_length


class IMRDataset(BaseMRIDataset):
    def _get_data_info(self):
        all_files = sorted(self.aty_kernel_datapath.rglob("*.pth"), key=lambda x: x.name)
        if self.data_usage == "train":
            used_files = [file for file in all_files if f"phantom{self.data_split_indicator}" not in file.name]
        elif self.data_usage == "test":
            used_files = [file for file in all_files if f"phantom{self.data_split_indicator}" in file.name]
        else:
            raise ValueError(f"Unknown split type: {self.data_usage}")

        radial_subsample = Radial.load(self.support_info_path)
        self.data = list()
        for file in used_files:
            aty = torch.load(self.aty_kernel_datapath / file.name)
            truth_smap = torch.load(self.truth_smap_datapath / file.name)
            self.data.append({**truth_smap, "aty": aty, "kernel": radial_subsample.kernel[1:]})

        self.full_sequence_length = len(self.data[0]["truth"])
        if self.fragment_length == -1:
            self.fragment_length = self.full_sequence_length


DATASET_MAP = {"cmr": CMRDataset, "imr": IMRDataset}

if __name__ == "__main__":
    test_obj = "imr"
    if test_obj == "cmr":
        dataset = CMRDataset(
            Path("/data/zz_group/zsj/MDCNN/truth_smaps/"),
            Path("/data/zz_group/zsj/MDCNN/spf14_cc8_delta5_nt350/"),
            data_usage="test",
            data_split_indicator=42,
            fragment_length=19,
            fragment_num=10,
        )
    elif test_obj == "imr":
        dataset = IMRDataset(
            Path("/data/zz_group/zsj/IMR/FLASH/truth_smaps_nsp_462/"),
            Path("/data/zz_group/zsj/IMR/FLASH/spf_7_ngap_66/"),
            Path("/data/zz_group/zsj/IMR/tinyGA13_spf7_ngap66_sub.pth"),
            data_usage="train",
            data_split_indicator=6,
            fragment_length=20,
            fragment_num=10,
        )

    loader = DataLoader(dataset, batch_size=1)
    for batch in loader:
        break

    loader2 = DataLoader(dataset, batch_size=2)
    for batch2 in loader2:
        break

    print(0)
