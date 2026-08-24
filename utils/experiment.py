import datetime
import logging
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from data.dataset_manager import DATASET_MAP
from model.Unrolled_CRNN import Unrolled_CRNN_typical
from utils.kspace import TOEP
from utils.metric import MAE_weighted, Metrics
from utils.configuration import ExperimentConfig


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
        self.config_yaml_filepath = Path(self.cfg.result_directory) / f"config_{ymd}_{hms}.yaml"
        self.checkpoint_directory = Path(self.cfg.result_directory) / f"{ymd}_{hms}"

    def _generate_model(self):
        if self.cfg.model_type == "crnn":
            self.network = Unrolled_CRNN_typical(
                self.cfg.model_cfg.sharetype,
                self.cfg.model_cfg.iteration,
                self.cfg.model_cfg.hch,
                self.cfg.model_cfg.ker,
                self.cfg.model_cfg.pad,
                self.cfg.model_cfg.groups,
                self.cfg.model_cfg.is_multi_branch,
                self.cfg.model_cfg.component_types,
                self.cfg.model_cfg.multi_scale,
            )
        else:
            raise ("Wrong model type.")

        self.network.to(self.cfg.train_cfg.device)
        return True

    def _genrate_dataset_for_training(self):
        trainset = DATASET_MAP[self.cfg.data_cfg.datatype](
            Path(self.cfg.data_cfg.truth_smap_datapath),
            Path(self.cfg.data_cfg.aty_kernel_datapath),
            self.cfg.data_cfg.support_info_path,
            "train",
            self.cfg.data_cfg.data_split_indicator,
            self.cfg.data_cfg.fragment_length,
            self.cfg.data_cfg.fragment_num,
        )
        testset = DATASET_MAP[self.cfg.data_cfg.datatype](
            Path(self.cfg.data_cfg.truth_smap_datapath),
            Path(self.cfg.data_cfg.aty_kernel_datapath),
            self.cfg.data_cfg.support_info_path,
            "test",
            self.cfg.data_cfg.data_split_indicator,
            self.cfg.data_cfg.fragment_length,
            self.cfg.data_cfg.fragment_num,
            self.cfg.data_cfg.random_seed,
        )
        finaltestset = DATASET_MAP[self.cfg.data_cfg.datatype](
            Path(self.cfg.data_cfg.truth_smap_datapath),
            Path(self.cfg.data_cfg.aty_kernel_datapath),
            self.cfg.data_cfg.support_info_path,
            "test",
            self.cfg.data_cfg.data_split_indicator,
            -1,
            1,
        )
        self.train_dataloader = DataLoader(trainset, batch_size=self.cfg.train_cfg.batch_size, shuffle=True)
        self.validate_dataloader = DataLoader(testset, batch_size=1, shuffle=False)
        self.final_dataloader = DataLoader(finaltestset, batch_size=1, shuffle=False)
        return True

    def _training_Setting(self):
        self.optimizer = torch.optim.AdamW(self.network.parameters(), lr=self.cfg.train_cfg.learning_rate)
        if self.cfg.train_cfg.losstype == "wMAE":
            self.lossfunction = MAE_weighted(
                self.cfg.data_cfg.fragment_length, self.cfg.train_cfg.fragment_intro, crop=self.cfg.train_cfg.crop, tdim=1, device=self.cfg.train_cfg.device
            )
        else:
            raise ("Wrong loss function type.")

        def lr_lambda(epoch):
            return 1.0 if epoch < 100 else 0.1

        self.lrscheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
        self.metric = Metrics(device=self.cfg.train_cfg.device, crop=self.cfg.train_cfg.crop, tdim=1)
        return True

    def train(self):
        Path(self.cfg.result_directory).mkdir(parents=True, exist_ok=True)
        self.checkpoint_directory.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(filename=self.log_filepath, level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
        self.cfg.save_config_to_yaml(self.config_yaml_filepath)

        for epoch in range(self.cfg.train_cfg.epochs):
            epochnumlog = f"Epoch {epoch + 1:03d}/{self.cfg.train_cfg.epochs}"
            # train
            tg0 = time.time()
            self.network.train()
            tloss = 0.0
            for data in self.train_dataloader:
                self.optimizer.zero_grad()
                truth, aty, kernel, smap = map(lambda t: t.to(self.cfg.train_cfg.device), data)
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
                    truth, aty, kernel, smap = map(lambda t: t.to(self.cfg.train_cfg.device), data)
                    toep_op = TOEP(kernel, smap)
                    output = self.network(aty, toep_op)
                    loss = self.lossfunction(output, truth)
                    vloss += loss.item()
                    self.metric.append(output[:, self.cfg.train_cfg.fragment_intro :], truth[:, self.cfg.train_cfg.fragment_intro :])
            vloss = vloss / len(self.validate_dataloader)
            tg2 = time.time()

            cmae, cpsnr, cssim, chfen, cdtmae = self.metric.average()
            self.metric.clean_lists()

            logging.info(epochnumlog)
            logging.info(f"{'Time (s)':15} | Train: {tg1 - tg0:6.2f}   Valid: {tg2 - tg1:6.2f}")
            logging.info(f"{'Loss':15} | Train: {tloss:10.7f}   Valid: {vloss:10.7f}")
            logging.info(f"{'Metrics':15} | MAE: {cmae:.7f}, PSNR: {cpsnr:.2f}, SSIM: {cssim:.4f}, HFEN: {chfen:.4f}, dtMAE: {cdtmae:.7f}")
            logging.info(f"{'Training:':15} | Learning rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            logging.info("=" * 60)

            if (epoch + 1) % 10 == 0 or (epoch == self.cfg.train_cfg.epochs - 1):
                torch.save(self.network.state_dict(), self.checkpoint_directory / f"CP_epoch_{epoch + 1:03d}.pth")

            self.lrscheduler.step(epoch)

        # training out; calculate long sequence performance
        self.metric.clean_lists()
        self.network.eval()
        with torch.no_grad():
            for data in self.final_dataloader:
                truth, aty, kernel, smap = map(lambda t: t.to(self.cfg.train_cfg.device), data)
                toep_op = TOEP(kernel, smap)
                output = self.network(aty, toep_op)
                self.metric.append(output, truth)
        self.metric.cat_batch()
        self.metric.save(self.checkpoint_directory / "metric.pth")


class Validate:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self._generate_model()
        self._generate_dataset_for_validate()

    @classmethod
    def generate_from_yaml(cls, yaml_path: Path):
        cfg = ExperimentConfig.generate_from_yaml(yaml_path)
        return cls(cfg=cfg)

    def _generate_model(self):
        self.network = Unrolled_CRNN_typical(
            self.cfg.model_cfg.sharetype,
            self.cfg.model_cfg.iteration,
            self.cfg.model_cfg.hch,
            self.cfg.model_cfg.ker,
            self.cfg.model_cfg.pad,
            self.cfg.model_cfg.groups,
            self.cfg.model_cfg.is_multi_branch,
            self.cfg.model_cfg.component_types,
            self.cfg.model_cfg.multi_scale,
        )
        self.network.to(self.cfg.train_cfg.device)
        return True

    def _load_param(self, filepath):
        self.network.load_state_dict(torch.load(filepath, map_location=self.cfg.train_cfg.device))

    def _generate_dataset_for_validate(self):
        finaltestset = DATASET_MAP[self.cfg.data_cfg.datatype](
            Path(self.cfg.data_cfg.truth_smap_datapath),
            Path(self.cfg.data_cfg.aty_kernel_datapath),
            self.cfg.data_cfg.support_info_path,
            "test",
            self.cfg.data_cfg.data_split_indicator,
            -1,
            1,
        )
        self.final_dataloader = DataLoader(finaltestset, batch_size=1, shuffle=False)
        self.metric = Metrics(device=self.cfg.train_cfg.device, crop=self.cfg.train_cfg.crop, tdim=1)
        return True

    def validate(self, trained_param_filepath: Path):
        self._load_param(trained_param_filepath)
        self.network.eval()
        with torch.no_grad():
            outputs = list()
            truths = list()
            for data in self.final_dataloader:
                truth, aty, kernel, smap = map(lambda t: t.to(self.cfg.train_cfg.device), data)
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
