from utils.experiment import Experiment
from utils.configuration import ExperimentConfig


cfg = ExperimentConfig.generate_from_yaml("configs/exp1_DBB_Res_MS24.yaml")
# cfg = ExperimentConfig.generate_from_yaml("configs/exp2_Baseline.yaml")


exp = Experiment(cfg=cfg)
exp.train()
