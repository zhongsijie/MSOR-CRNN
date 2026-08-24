from pathlib import Path

import torch
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.animation import FFMpegWriter


def _load_image(imgs: torch.Tensor):
    return imgs.view(-1, *imgs.shape[-2:]).abs()


def make_animation(imgs, title, gif_filepath: Path, fps: int = 25, dpi: int = 100, cmap="gray", mode="save"):
    imgs = _load_image(imgs)
    vmax = imgs.max()

    # fig = plt.figure(figsize=(6, 6))
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1)
    ax.axis("off")
    im = ax.imshow(imgs[0], cmap=cmap, vmax=0.8 * vmax)
    title_text = ax.set_title(f"{title} #0")

    def update(i):
        frame = imgs[i]
        # handle dtype differences: matplotlib accepts floats in [0,1] or uint8
        im.set_data(frame)
        title_text.set_text(f"{title}_#{i}")
        return (im, title_text)

    interval = 1000 / fps  # ms per frame
    anim = animation.FuncAnimation(fig, update, frames=len(imgs), interval=interval, blit=False, repeat=True)

    if mode == "show":
        plt.show()
        plt.close(fig)
    elif mode == "save":
        gif_filepath.parent.mkdir(parents=True, exist_ok=True)
        writer = FFMpegWriter(fps=fps, codec="ffv1")
        anim.save(gif_filepath, writer=writer, dpi=dpi)
    else:
        raise ("ERROR mode.")

    return True


if __name__ == "__main__":
    data = torch.load("tmp/tmp_result_251118_193632.pth")
    rec = data["rec"]
    truth = data["tru"]
    make_animation(rec, "recon", Path("tmp/rec.gif"))
    make_animation(truth, "truth", Path("tmp/tru.gif"))
    make_animation(rec.abs() - truth.abs(), "error", Path("tmp/err.gif"))
