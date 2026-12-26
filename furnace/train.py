"""Train the inspection model while metering every watt-hour that goes in."""

import copy
import math
import time

import numpy as np
import torch
from torch.optim.swa_utils import update_bn

from .model import Inspector

BATCH = 64
PEAK_RATE = 1e-3  # learning rate
STRETCH = 2048  # images to train on between looks at the meter
CHECKS = 10  # on held-out images, spread over a run


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def now():
    """Time, once the GPU has really finished what it was given."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.monotonic()


def half_precision():
    """What makes a GPU train fastest. A CPU keeps to full precision."""
    return torch.autocast(device().type, torch.float16, enabled=device().type == "cuda")


def new_model(seed=0):
    torch.manual_seed(seed)
    return Inspector().to(device(), memory_format=torch.channels_last)


def to_device(pictures, labels):
    return torch.from_numpy(pictures).to(device()), torch.from_numpy(labels).to(device())


@torch.no_grad()
def errors(net, pictures, labels):
    """Height error in mm on each picture."""
    net.eval()
    with half_precision():
        guesses = [net(batch) for batch in pictures.split(BATCH)]
    net.train()
    return (torch.cat(guesses).float() - labels).cpu().numpy()


class Trainer:
    """Trains in short stretches, so time and energy can be read between them."""

    def __init__(self, net, pictures, labels, seed=0):
        self.net, self.pictures, self.labels = net, pictures, labels
        self.optimizer = torch.optim.AdamW(net.parameters(), lr=PEAK_RATE)
        self.scaler = torch.amp.GradScaler("cuda", enabled=device().type == "cuda")
        self.dice = torch.Generator().manual_seed(seed)

    def step(self, rate):
        for group in self.optimizer.param_groups:
            group["lr"] = rate
        pick = torch.randint(len(self.labels), (BATCH,), generator=self.dice).to(device())
        with half_precision():
            guess = self.net(self.pictures[pick])
        loss = torch.nn.functional.smooth_l1_loss(guess.float() / 10, self.labels[pick] / 10)
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

    def stretch(self, rate, images=math.inf, seconds=math.inf):
        """Train on this many images, or for this long if that ends first. Returns (start, end, images)."""
        start, done = now(), 0
        while done < images and time.monotonic() - start < seconds:
            self.step(rate)
            done += BATCH
            if done % (4 * BATCH) == 0:
                now()  # do not let the clock run ahead of the GPU
        return start, now(), done


def train(net, day, held_out, meter, goal=None, watt_hours=None, warm_up=60.0, seed=0):
    """Train on `goal` images, or until the energy budget is used up.

    "Images learned" counts one image each time the network trains on it: forward pass, backward
    pass, weight update. The meter is stopped while the model is checked on held-out images.
    """
    if warm_up:  # bring clocks and temperature to where they will stay, by training a copy
        Trainer(copy.deepcopy(net), *day, seed).stretch(PEAK_RATE / 10, seconds=warm_up)
    trainer = Trainer(net, *day, seed)

    images, seconds, energy = 0, 0.0, 0.0
    curve = [_check(net, day, held_out, images, energy)]
    stretches, used = [], 0.0
    while used < 1:
        rate = PEAK_RATE * (0.02 + 0.98 * math.cos(math.pi / 2 * used) ** 2)  # ease off to the end
        start, end, count = trainer.stretch(rate, STRETCH)
        images, seconds = images + count, seconds + end - start
        energy += meter.watt_hours(start, end)
        stretches.append((start, end))
        used = images / goal if goal else energy / watt_hours
        if used >= len(curve) / CHECKS:  # the last check comes at the end
            curve.append(_check(net, day, held_out, images, energy))
            print(
                "  {images:>8,} images  {watt_hours:6.3f} Wh  error {error_mm:5.1f} mm".format(**curve[-1]),
                flush=True,
            )
    return {
        "images": images,
        "seconds": seconds,
        "watt_hours": energy,
        "watts": energy * 3600 / seconds,
        "images_per_watt_hour": images / energy,
        "images_per_second": images / seconds,
        "curve": curve,
        "stretches": stretches,
    }


def try_out(size, seconds=5.0):
    """(works, what happened) after a real burst of training on noise at full batch size."""
    conv = torch.nn.functional.conv2d
    picture, kernel = torch.rand(4, 8, 64, 64), torch.rand(16, 8, 3, 3)
    if not torch.allclose(
        conv(picture.to(device()), kernel.to(device())).cpu(), conv(picture, kernel), rtol=1e-3
    ):
        return False, f"{torch.__version__} computes wrong results on this GPU"
    pictures = torch.randint(256, (2 * BATCH, size, size), dtype=torch.uint8, device=device())
    labels = torch.full((2 * BATCH,), 50.0, device=device())
    net = new_model()
    trainer = Trainer(net, pictures, labels)
    trainer.stretch(PEAK_RATE / 10, seconds=seconds / 2)
    start, end, images = trainer.stretch(PEAK_RATE / 10, seconds=seconds)
    if not np.isfinite(errors(net, pictures, labels)).all():
        return False, f"{torch.__version__} trains, but the result is not a number"
    return True, f"{torch.__version__} trains {images / (end - start):.0f} images per second"


def _check(net, day, held_out, images, energy):
    # BatchNorm's running averages trail behind a network that still changes fast: they made one that was
    # 20 mm off look 2,855 mm off. So work them out afresh first.
    with half_precision():
        update_bn(day[0][: 16 * BATCH].split(BATCH), net)
    error = float(abs(errors(net, *held_out)).mean())
    return {"images": images, "watt_hours": energy, "error_mm": error}
