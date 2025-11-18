# define a very long string to organiaze and record model, data, training, testing, et,al.
import torch
import datetime
import time
import logging
from pathlib import Path
from model.Unrolled_CRNN import Unrolled_CRNN_typical
from data.dataset_manager import DATASET_MAP
from torch.utils.data import DataLoader
from utils.metric import MAE_weighted, Metrics
from utils.kspace import TOEP
from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    # model
    sharetype: str
    num_blocks: int
    hch: int
    ker: int
    pad: int
    groups: int
    is_multi_branch: bool
    component_types: list
    multi_scale: list

    # data
    datatype: str
    truth_smap_datapath: str
    aty_kernel_datapath: str
    support_info_path: str
    data_split_indicator: int
    fragment_length: int
    fragment_num: int
    random_seed: int

    # training
    batch_size: int
    learning_rate: float
    fragment_intro: int
    epochs: int
    device: str
    crop: int

    # path
    result_directory: str

    def check(self):
        assert self.datatype in ["imr", "cmr"]

    def log(self):
        logging.info("==== Experiment Configuration ====")
        for field in self.__dataclass_fields__:
            value = getattr(self, field)
            logging.info(f"{field:25s}: {value}")
        logging.info("===================================")


class Experiment:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.cfg.check()
        self._ensure_path()
        self._generate_model()
        self._genrate_dataset_for_training()
        self._training_Setting()

    def _ensure_path(self):
        timestamp = datetime.datetime.now()
        ymd, hms = timestamp.strftime("%y%m%d"), timestamp.strftime("%H%M%S")
        self.log_filepath = Path(self.cfg.result_directory) / f"{ymd}_{hms}.log"
        self.checkpoint_directory = Path(self.cfg.result_directory) / f"{ymd}_{hms}"

    def _generate_model(self):
        self.network = Unrolled_CRNN_typical(
            self.cfg.sharetype,
            self.cfg.num_blocks,
            self.cfg.hch,
            self.cfg.ker,
            self.cfg.pad,
            self.cfg.groups,
            self.cfg.is_multi_branch,
            self.cfg.component_types,
            self.cfg.multi_scale,
        )
        self.network.to(self.cfg.device)
        return True

    def _genrate_dataset_for_training(self):
        trainset = DATASET_MAP[self.cfg.datatype](
            Path(self.cfg.truth_smap_datapath),
            Path(self.cfg.aty_kernel_datapath),
            self.cfg.support_info_path,
            "train",
            self.cfg.data_split_indicator,
            self.cfg.fragment_length,
            self.cfg.fragment_num,
        )
        testset = DATASET_MAP[self.cfg.datatype](
            Path(self.cfg.truth_smap_datapath),
            Path(self.cfg.aty_kernel_datapath),
            self.cfg.support_info_path,
            "test",
            self.cfg.data_split_indicator,
            self.cfg.fragment_length,
            self.cfg.fragment_num,
            self.cfg.random_seed,
        )
        finaltestset = DATASET_MAP[self.cfg.datatype](
            Path(self.cfg.truth_smap_datapath),
            Path(self.cfg.aty_kernel_datapath),
            self.cfg.support_info_path,
            "test",
            self.cfg.data_split_indicator,
            -1,
            1,
        )
        self.train_dataloader = DataLoader(trainset, batch_size=self.cfg.batch_size, shuffle=True)
        self.validate_dataloader = DataLoader(testset, batch_size=1, shuffle=False)
        self.final_dataloader = DataLoader(finaltestset, batch_size=1, shuffle=False)
        return True

    def _training_Setting(self):
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.cfg.learning_rate)
        self.lossfunction = MAE_weighted(self.cfg.fragment_length, self.cfg.fragment_intro, crop=self.cfg.crop, tdim=1, device=self.cfg.device)

        def lr_lambda(epoch):
            return 1.0 if epoch < 100 else 0.1

        self.lrscheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.metric = Metrics(device=self.cfg.device, crop=self.cfg.crop, tdim=1)
        return True

    def train(self):
        Path(self.cfg.result_directory).mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=self.log_filepath, level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
        self.cfg.log()
        self.checkpoint_directory.mkdir(parents=True, exist_ok=True)

        for epoch in range(self.cfg.epochs):
            epochnumlog = f"Epoch {epoch + 1:03d}/{self.cfg.epochs}"
            # train
            tg0 = time.time()
            self.network.train()
            tloss = 0.0
            for data in self.train_dataloader:
                self.optimizer.zero_grad()
                truth, aty, kernel, smap = map(lambda t: t.to(self.cfg.device), data)
                toep_op = TOEP(kernel, smap)
                output = self.network(aty, toep_op)
                loss = self.lossfunction(output, truth)
                loss.backward()
                self.optimizer.step()
                tloss += loss.item()
            tloss = tloss / len(self.train_dataloader)
            tg1 = time.time()

            self.network.eval()
            vloss = 0.0
            with torch.no_grad():
                for data in self.validate_dataloader:
                    truth, aty, kernel, smap = map(lambda t: t.to(self.cfg.device), data)
                    toep_op = TOEP(kernel, smap)
                    output = self.network(aty, toep_op)
                    loss = self.lossfunction(output, truth)
                    vloss += loss.item()
                    self.metric.append(output[:, self.cfg.fragment_intro :], truth[:, self.cfg.fragment_intro :])
            vloss = vloss / len(self.validate_dataloader)
            tg2 = time.time()

            cmae, cpsnr, cssim, chfen, cdtmae = self.metric.average()
            self.metric.clean_lists()

            logging.info(epochnumlog)
            logging.info(f"{'Time (s)':15} | Train: {tg1 - tg0:6.2f}   Valid: {tg2 - tg1:6.2f}")
            logging.info(f"{'Loss':15} | Train: {tloss:10.7f}   Valid: {vloss:10.7f}")
            logging.info(f"{'Metrics':15} | MAE {cmae:.7f}, PSNR {cpsnr:.2f}, SSIM {cssim:.4f}, HFEN {chfen:.4f}, dtMAE {cdtmae:.7f}")
            logging.info("=" * 60)

            if (epoch + 1) % 10 == 0 or (epoch == self.cfg.epochs - 1):
                torch.save(self.network.state_dict(), self.checkpoint_directory / f"CP_epoch_{epoch + 1:03d}.pth")

            self.lrscheduler.step(epoch)

        # training out; calculate long sequence performance
        self.metric.clean_lists()
        self.network.eval()
        with torch.no_grad():
            for data in self.final_dataloader:
                truth, aty, kernel, smap = map(lambda t: t.to(self.cfg.device), data)
                toep_op = TOEP(kernel, smap)
                output = self.network(aty, toep_op)
                self.metric.append(output, truth)
        self.metric.cat_batch()
        self.metric.save(self.checkpoint_directory / "metric.pth")


class Validate:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self._generate_model()
        self._genrate_dataset_for_validate()

    def _generate_model(self):
        self.network = Unrolled_CRNN_typical(
            self.cfg.sharetype,
            self.cfg.num_blocks,
            self.cfg.hch,
            self.cfg.ker,
            self.cfg.pad,
            self.cfg.groups,
            self.cfg.is_multi_branch,
            self.cfg.component_types,
            self.cfg.multi_scale,
        )
        self.network.to(self.cfg.device)
        return True

    def _load_param(self, filepath):
        self.network.load_state_dict(torch.load(filepath, map_location=self.cfg.device))

    def _genrate_dataset_for_validate(self):
        finaltestset = DATASET_MAP[self.cfg.datatype](
            Path(self.cfg.truth_smap_datapath),
            Path(self.cfg.aty_kernel_datapath),
            self.cfg.support_info_path,
            "test",
            self.cfg.data_split_indicator,
            -1,
            1,
        )
        self.final_dataloader = DataLoader(finaltestset, batch_size=1, shuffle=False)
        self.metric = Metrics(device=self.cfg.device, crop=self.cfg.crop, tdim=1)
        return True

    def validate(self, filepath):
        self._load_param(filepath)
        self.network.eval()
        with torch.no_grad():
            outputs = list()
            truths = list()
            for data in self.final_dataloader:
                truth, aty, kernel, smap = map(lambda t: t.to(self.cfg.device), data)
                toep_op = TOEP(kernel, smap)
                output = self.network(aty, toep_op)
                self.metric.append(output, truth)
                outputs.append(output.cpu())
                truths.append(truth.cpu())
                break

            self.metric.cat_batch()
            outputs = torch.cat(outputs)
            truths = torch.cat(truths)

        return outputs, truths, self.metric
