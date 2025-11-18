from configs.yaml_to_config import load_config
from utils.experiment import Experiment

# cfg = load_config("configs/exp1_DBB_Res_MS24.yaml")
# cfg = load_config("configs/exp2_Baseline.yaml")
cfg = load_config("configs/exp3_DBB_Res.yaml")
# cfg = load_config("configs/exp4_DBB_MS24.yaml")

exp = Experiment(cfg=cfg)
exp.train()
