import ast
import logging
from dataclasses import dataclass, fields
from pathlib import Path
import yaml
from typing import Union


@dataclass(eq=True)
class CRNNConfig:
    sharetype: str
    iteration: int
    hch: int
    ker: int
    pad: int
    groups: int
    is_multi_branch: bool
    component_types: list
    multi_scale: list


@dataclass(eq=True)
class UnetConfig:
    depth: int
    features: list


@dataclass(eq=True)
class LSFPNetConfig:
    sharetype: str
    iteration: int
    depth: int
    learning_svd: bool


@dataclass(eq=True)
class DataConfig:
    # data
    datatype: str
    truth_smap_datapath: str
    aty_kernel_datapath: str
    support_info_path: str
    data_split_indicator: int
    fragment_length: int
    fragment_num: int
    random_seed: int


@dataclass(eq=True)
class TrainConfig:
    # training
    losstype: str
    batch_size: int
    learning_rate: float
    fragment_intro: int
    epochs: int
    device: str
    crop: int


MODEL_CONFIG_MAP = {"crnn": CRNNConfig, "unet": UnetConfig, "lsfp": LSFPNetConfig}


def _construct_dataclass(dc_cls, raw_dict):
    kwargs = {}
    for f in fields(dc_cls):
        val = raw_dict.get(f.name)

        if isinstance(val, str):
            if val.lower() in {"none", "null"}:
                val = None
            else:
                try:
                    val = ast.literal_eval(val)
                except Exception:
                    pass

        kwargs[f.name] = val

    return dc_cls(**kwargs)


@dataclass(eq=True)
class ExperimentConfig:
    model_type: str
    model_cfg: Union[CRNNConfig, UnetConfig, LSFPNetConfig]
    data_cfg: DataConfig
    train_cfg: TrainConfig
    result_directory: str

    def check(self):
        assert self.data_cfg.datatype in ["cmr", "imr"]

    def log(self):
        pass

    def save_config_to_yaml(self, config_path: Union[Path, str]):
        if isinstance(config_path, str):
            config_path = Path(config_path)
        config_path.parent.mkdir(parents=True, exist_ok=True)

        def encode(obj):
            if hasattr(obj, "__dataclass_fields__"):
                return {k: encode(getattr(obj, k)) for k in obj.__dataclass_fields__}
            return obj

        with open(config_path, "w") as f:
            yaml.safe_dump(encode(self), f, sort_keys=False)

    @classmethod
    def generate_from_yaml(cls, config_path: Union[Path, str]):
        with open(config_path, "r") as f:
            raw_cfg = yaml.safe_load(f)

        model_type = raw_cfg["model_type"].lower()
        if model_type not in MODEL_CONFIG_MAP:
            raise ValueError(f"Unknown model_type={model_type}")

        model_cfg_cls = MODEL_CONFIG_MAP[model_type]

        # 构造嵌套 dataclass
        model_cfg = _construct_dataclass(model_cfg_cls, raw_cfg["model_cfg"])
        data_cfg = _construct_dataclass(DataConfig, raw_cfg["data_cfg"])
        train_cfg = _construct_dataclass(TrainConfig, raw_cfg["train_cfg"])

        return cls(
            model_type=model_type,
            model_cfg=model_cfg,
            data_cfg=data_cfg,
            train_cfg=train_cfg,
            result_directory=raw_cfg["result_directory"],
        )


if __name__ == "__main__":
    cfg = ExperimentConfig.generate_from_yaml("configs/exp1_DBB_Res_MS24.yaml")
    cfg.save_config_to_yaml("testconfig_save.yaml")
    cfg2 = ExperimentConfig.generate_from_yaml("testconfig_save.yaml")
    print("save & reload well ? ", cfg == cfg2)
