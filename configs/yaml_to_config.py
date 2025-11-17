import yaml
from pathlib import Path
from utils.experiment import ExperimentConfig  # 修改为实际路径


def load_config(path: str) -> ExperimentConfig:
    """
    从 YAML 文件加载 ExperimentConfig。
    """
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    cfg = ExperimentConfig(**data)
    cfg.check()

    return cfg


def load_all_configs(folder: str) -> dict:
    """
    扫描目录内所有 .yaml/.yml 文件，返回 {filename: ExperimentConfig}
    """
    folder = Path(folder)
    configs = {}

    for file in folder.glob("*.yaml"):
        configs[file.stem] = load_config(file)

    return configs
