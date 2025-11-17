from configs.yaml_to_config import load_config
from utils.experiment import Experiment

cfg = load_config("configs/exp1.yaml")
# cfg = load_config("configs/exp2.yaml")
exp = Experiment(cfg=cfg)
exp.train()
