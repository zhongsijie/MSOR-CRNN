import torch
from pathlib import Path
from utils.experiment import Validate
import matplotlib.pyplot as plt

Path("tmp").mkdir(parents=True, exist_ok=True)
validate_param = Path("experiments/DBB_Res_MS24/251118_193632/CP_epoch_120.pth")
validate_config = validate_param.parent.parent / f"config_{validate_param.parent.name}.yaml"

val = Validate.generate_from_yaml(validate_config)
outputs, truths, metric = val.validate(validate_param)
torch.save({"rec": outputs, "tru": truths}, f"tmp/tmp_result_{validate_param.parent.name}.pth")
metric.save(f"tmp/tmp_metric_{validate_param.parent.name}.pth")

# # # # visualization # # # #

batch = 0
fig = plt.figure()
for t in range(5):
    tid = 3 * t
    ax = fig.add_subplot(3, 5, 1 + t)
    ax.imshow(truths[batch, tid, 0].abs(), cmap="gray", vmax=1)
    ax.axis("off")
    ax = fig.add_subplot(3, 5, 6 + t)
    ax.imshow(outputs[batch, tid, 0].abs(), cmap="gray", vmax=1)
    ax.axis("off")
    ax = fig.add_subplot(3, 5, 11 + t)
    ax.imshow((outputs[batch, tid, 0].abs() - truths[batch, tid, 0].abs()).abs(), cmap="gray", vmax=0.1)
    ax.axis("off")

fig.show()

for r, name in enumerate(["mae", "psnr", "ssim", "hfen", "dtmae"]):
    print(name, ":", len(getattr(metric, name)), getattr(metric, name).shape)

fig = plt.figure()
for r, name in enumerate(["mae", "psnr", "ssim", "hfen", "dtmae"]):
    ax = fig.add_subplot(1, 5, r + 1)
    ax.plot(getattr(metric, name)[batch, :, 0], color="r")

fig.show()

input("wait Enter.")
