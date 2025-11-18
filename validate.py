import torch
from pathlib import Path
from configs.yaml_to_config import load_config
from utils.experiment import Validate
import matplotlib.pyplot as plt

Path("tmp").mkdir(parents=True, exist_ok=True)

cfg = load_config("configs/exp1_DBB_Res_MS24.yaml")
val = Validate(cfg=cfg)
outputs1, truths1, metric1 = val.validate("/home/zz_group/zsj/MSOR/experiments/DBB_MS24/251117_151258/CP_epoch_060.pth")
torch.save({"rec": outputs1, "tru": truths1}, "tmp/tmp_result_exp1.pth")
metric1.save("tmp/tmp_metric_exp1.pth")


cfg2 = load_config("configs/exp2_Baseline.yaml")
val2 = Validate(cfg=cfg2)
outputs2, truths2, metric2 = val2.validate("/home/zz_group/zsj/MSOR/experiments/Baseline/251117_141929/CP_epoch_060.pth")
torch.save({"rec": outputs2, "tru": truths2}, "tmp/tmp_result_exp2.pth")
metric2.save("tmp/tmp_metric_exp2.pth")


# # # # visualization # # # #

batch = 0
fig = plt.figure()
for t in range(5):
    tid = 3 * t
    ax = fig.add_subplot(5, 5, 1 + t)
    ax.imshow(truths1[batch, tid, 0].abs(), cmap="gray", vmax=1)
    ax.axis("off")
    ax = fig.add_subplot(5, 5, 6 + t)
    ax.imshow(outputs1[batch, tid, 0].abs(), cmap="gray", vmax=1)
    ax.axis("off")
    ax = fig.add_subplot(5, 5, 11 + t)
    ax.imshow(outputs2[batch, tid, 0].abs(), cmap="gray", vmax=1)
    ax.axis("off")
    ax = fig.add_subplot(5, 5, 16 + t)
    ax.imshow((outputs1[batch, tid, 0].abs() - truths1[batch, tid, 0].abs()).abs(), cmap="gray", vmax=0.1)
    ax.axis("off")
    ax = fig.add_subplot(5, 5, 21 + t)
    ax.imshow((outputs2[batch, tid, 0].abs() - truths1[batch, tid, 0].abs()).abs(), cmap="gray", vmax=0.1)
    ax.axis("off")

fig.show()

for r, name in enumerate(["mae", "psnr", "ssim", "hfen", "dtmae"]):
    print(name, ":", len(getattr(metric1, name)), getattr(metric1, name).shape)

fig = plt.figure()
for r, name in enumerate(["mae", "psnr", "ssim", "hfen", "dtmae"]):
    ax = fig.add_subplot(1, 5, r + 1)
    ax.plot(getattr(metric1, name)[batch, :, 0], color="r", label="exp1_DBB_MS24")
    ax.plot(getattr(metric2, name)[batch, :, 0], color="b", label="exp2_Baseline")
    ax.legend()

fig.show()

input("wait Enter.")
