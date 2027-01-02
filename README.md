# Sundial

Starter code for the two measurements in the proposal.

| Folder | Question it answers | Runs on |
|---|---|---|
| `furnace/` | **Night-Shift Furnace:** how many images does a GPU learn from per watt-hour of heat, at each power mode? | Jetson Orin Nano Super |
| `shadow_ruler/` | **Shadow Ruler:** how far off is a wall height read from its shadow, and what makes it worse? | PC with the RTX 5060 Ti, using Blender |

`examples/` shows what comes out. It is a small trial run made without a GPU, **not numbers for the paper**.
`tests/` checks the code.

## Set up

Run everything from this folder, in a Python environment of its own (Python 3.10 or newer):

```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
python -m pytest
```

On Windows, the first two lines are `py -m venv env` and `env\Scripts\activate`; if PowerShell refuses the
second, use the Command Prompt. On the Jetson, run `sudo apt install -y python3-venv` first. Tests that need
PyTorch or Blender are skipped where those are not installed.

## Night-Shift Furnace, on the Jetson

**1. Install PyTorch.** Which one depends on the JetPack version, and the wrong one runs without the GPU
or not at all. Look first:

```bash
cat /etc/nv_tegra_release
```

`# R39` means JetPack 7.2:

```bash
pip install torch==2.15.0
```

`# R36` means JetPack 6.2, which needs a build made for it and a few extra libraries:

```bash
sudo apt-get install -y libopenblas-dev libnuma1 libatomic1
wget https://developer.download.nvidia.com/compute/cudss/0.7.1/local_installers/cudss-local-tegra-repo-ubuntu2204-0.7.1_0.7.1-1_arm64.deb
sudo dpkg -i cudss-local-tegra-repo-ubuntu2204-0.7.1_0.7.1-1_arm64.deb
sudo cp /var/cudss-local-tegra-repo-ubuntu2204-0.7.1/cudss-*-keyring.gpg /usr/share/keyrings/
sudo apt-get update && sudo apt-get -y install cudss
pip install "numpy<2" https://github.com/ultralytics/assets/releases/download/v0.0.0/torch-2.10.0-cp310-cp310-linux_aarch64.whl
```

If `check` below then says that `libcublas` was not found, CUDA itself is missing. This adds it:

```bash
sudo apt-get install -y nvidia-jetpack
```

**2. Measure.**

```bash
python -m furnace check
python -m furnace sweep --images 10000 --repeats 1 --out runs/trial
python -m furnace sweep
python -m furnace report
```

- `check` says what is missing, line by line. Go on when every line says `ok`.
- The first `sweep` is a short trial. The second is the real one: three rounds at every power mode. Each run trains
  the same new model on the same 100,000 images (4,096 different ones, about 24 times each), so the modes differ
  only in energy and time. Stop it whenever you like; the same command carries on where it stopped. Over SSH, start
  it inside `tmux` so that a lost connection does not end it.
- All runs in one folder have to come from the same JetPack and PyTorch. `sweep` measures its runs again after either
  changes, and `report` refuses a mix. To measure modes that only another version offers, use a second `--out` folder.
- `report` prints the table, scales the result to a lunar night and draws `images_per_wh.pdf`.

For numbers you can compare: log in over SSH and stop the desktop (`sudo init 3`), leave the fan and the room as
they are for all modes, and do not run `jetson_clocks` or `jtop`.

**7 W is probably not available.** Only JetPack 6.2 and 6.2.1 offered 7 W next to 25 W. Later versions offer
15 W, 25 W and MAXN_SUPER (no fixed limit). A board flashed without the Super settings offers 15 W and 7 W
only. The sweep measures whatever the board offers, so the 7 W in the proposal may have to go.

**Expect the modes to come out close.** In [someone else's runs on this board](https://github.com/Adraxem/jetson-inference-power/blob/7a1c5ea027c0d7383eada43b2313393fbeeeb629/data/waveforms.csv),
training ResNet-18 took nearly the same energy per image at 15 W, 25 W and MAXN_SUPER, never more than 8% apart.
If yours do too, that is the finding: the heat you need decides how much is learned, the mode only how fast. At the
speeds measured there, 100,000 images take 11 minutes at 15 W and 8 in the faster modes, so the whole sweep takes
about two hours.

**A power mode in name only.** Sometimes the board names a mode without having applied it: some program used the GPU
before the mode was set at boot, or the board was flashed without the Super firmware, which keeps the GPU at 625 MHz
or less. `check` and `sweep` notice this. In the second case, flash the board again with NVIDIA's SDK Manager:
the installer image of JetPack 7.2.0 [leaves the Super firmware out](https://forums.developer.nvidia.com/t/377003).
For the first: if a reboot does not help and you have installed
`jtop`, switch its service off (`sudo systemctl disable jtop.service`) and reboot. On JetPack 7.2.1 it can also be
NVIDIA's own container service. This makes it wait its turn, from the next boot on:

```bash
sudo mkdir -p /etc/systemd/system/nvidia-cdi-refresh.service.d
printf '[Unit]\nAfter=nvpmodel.service\n' | sudo tee /etc/systemd/system/nvidia-cdi-refresh.service.d/after-nvpmodel.conf
```

**3. The nightly loop**, the part that would run on the rover: retrain on the day's images, then put the new
model to work only if it beats the old one on images neither has seen.

```bash
python -m furnace night --day 1
python -m furnace night --day 2
```

To try `sweep` and `night` without a Jetson, run `pip install torch` and add `--fake-watts 15`. For `sweep`, also
add `--images 2000 --repeats 1`, because 100,000 images take hours without a GPU. Those results are marked as
simulated, and `report` leaves them out unless you add `--allow-simulated`.

## Shadow Ruler, on the PC

**1. Install Blender 5.3.1** (NVIDIA driver 580 or newer) or **5.2 LTS** (5.2.6 or newer, driver 575) from
blender.org. Not 5.3.0, which crashes on RTX 50 cards, and not the Microsoft Store version, which this code
cannot start. If Blender is not found by itself, add `--blender <path to blender>`.

**2. Measure.**

```bash
python -m shadow_ruler check
python -m shadow_ruler render quick
python -m shadow_ruler measure quick
```

- `check` renders two scenes whose answer is known exactly and compares. Go on only if both say `ok`. If not, try
  `--device CUDA`, and if that passes, add it to every `render` and `picture` below too.
- `quick` is 9 renders, to see it all work once.

Then the real ones:

```bash
python -m shadow_ruler render paper
python -m shadow_ruler measure paper
python -m shadow_ruler picture
```

- `paper` is 720 renders and needs about 1.5 GB. It says how long is left. Stop it whenever you like: the
  same command carries on, and `measure paper` works with what is finished. After a change of device or Blender
  version, `render` makes everything again, and `measure` waits until all renders come from the same set-up.
- `measure` writes three things. `height_error.pdf` is the figure: a dot is the RMS error over all grounds and
  both Sun heights, and the dark line on it is the 90% confidence range of that error. Where half the readings or more
  failed, there is no dot. `summary.csv` has the same numbers for every single condition. `heights.csv` has every
  reading, with a `misfit` that says how badly the light fits the formula. It grows with rough ground, but shows
  neither a wrong slope nor an uneven foot.
- `picture` renders the scene for the Visual Aid Page, plain and with labels.

Without a GPU, `render cpu --device CPU` does all the same conditions at lower quality; that is how `examples/`
was made.

## What the trial run says

144 renders made without a GPU: a 1 m wall built up to 10% too high or too low, a camera 2,048 pixels wide, and
eight different grounds for each Sun height. Typical error (RMS), with the Sun at 1.5° and 2° taken together.
"Rising" and "falling" are meant walking away from the wall:

| Ground | With the panel | Assuming flat ground |
|---|---|---|
| Level, smooth | 3 mm | 2 mm |
| Level, 10 mm bumps | 16 mm | 10 mm |
| Level, 20 mm bumps | 33 mm | 18 mm |
| Rising 0.5°, 10 mm bumps | 17 mm | 220 mm |
| Falling 0.5°, 10 mm bumps | 19 mm | 390 mm |
| Rising 2°, 10 mm bumps | 21 mm | 530 mm |

![Height error against camera resolution, ground slope and ground bumps, with and without the reference panel](examples/height_error.png)

- **The panel is what makes it work on a slope.** On level ground it costs some accuracy, because its own shadow
  has to be read too and it stands on bumps itself. Levelling the ground under its foot would take about a fifth
  off the error on 10 mm bumps (worked out from 3,000 random grounds).
- **Bumps set the limit, not the camera.** Where the shadow can be read at all, 512 pixels do as well as 2,048.
  But 256 are too few with the Sun at 1.5° on level ground, and at both Sun heights on ground that falls by 0.5°.
  With the Sun at 1.5° on such falling ground, even 1,024 are too few.
- **The soil matters.** In 30 more renders, of smooth ground at every slope, treating sunlit soil as evenly bright
  would cost up to 68 mm with the panel. The correction leaves about 5 mm at most.

## How it works

**Furnace.** A ResNet-18 learns to read how far off a wall is from pictures of its shadow, while the Jetson's own
power meter runs. One image counts as learned each time the network trains on it. All the power the module draws
ends up as heat, so the same watt-hours could keep a rover warm. The pictures come from the shadow formula, not
from Blender: how many are learned per watt-hour depends on their size, not on what they show.

**Shadow Ruler.** The Sun is half a degree wide, so a shadow has no sharp end: for a 1 m wall on level ground, the
light comes back over 8 to 14 m. The code fits that whole ramp instead of looking for an edge.

![A low Sun throws the long shadows of a wall and a white panel across graded ground, watched by a rover](examples/scene_labelled.jpg)

Three things would spoil it:

- **Slope.** Ground tilted by 0.5° shifts the shadow as much as a 20 to 50 cm change in the wall. So a white
  panel of known height stands beside the wall, and its shadow gives the slope away. It also takes out any
  error in the Sun's height. The rover would have to bring this panel: it is 1 m tall and 1.5 m wide.
- **The soil.** Moon soil looks several times brighter with the Sun behind the camera than ahead of it. The code
  learns that from the sunlit ground on both sides of the shadow and divides it out.
- **The lens.** It spreads a little light over the whole picture, also into the shadow. The code takes off what it
  sees where the panel's shadow is full.

Wall and panel stand on the same bumps as everything else, and a wall's height counts from its own foot.

## Assumptions

| What | Value | Why |
|---|---|---|
| Sun | 0.533° wide, evenly bright, 1.5° and 2° high | [Its mean size at the Earth's and Moon's distance](https://nssdc.gsfc.nasa.gov/planetary/factsheet/sunfact.html); heights from the proposal |
| Ground | Bumps of 0 to 20 mm RMS and up to 10 m long, slopes of −0.5° (falling away) to 2° | NASA's target for graded sites is 1 cm and ±1°, [as quoted here](https://arxiv.org/abs/2311.01697). Not −1°: with the Sun at 1.5° the shadow would then fade out 245 m away |
| Shape of the bumps | Hurst exponent 0.8 | [0.6 to 0.85 measured at Chang'e-4](https://doi.org/10.1029/2021GL094931) |
| Wall and panel | Wall 0.9 to 1.1 m tall and 4 m wide; panel 1 m tall and 1.5 m wide, 1.5 m beside it | Our choice. Much narrower, and sunlight coming in from both sides spoils the panel's shadow |
| Soil brightness | McEwen's lunar-Lambert law and Allen's curve of the Moon's phases | The law as coded in [USGS ISIS](https://github.com/DOI-USGS/ISIS3); the curve, and how the two combine, as in [celestiary](https://github.com/celestiary/web/blob/ab587d02dc7ca35cafa3a7fe892062d4cf702017/js/scene/lunarPhotometry.js). Neither was fitted this close to the horizon |
| Soil patchiness | 3% RMS | Assumed |
| Camera | On a 2 m mast, 90° view, 12 bits, 10,000 electrons, 2% of the light spread over the picture by the lens | Assumed, typical for an industrial camera |
| Lunar night | 9,700 Wh over 150 h for the whole crewed rover, over 90% of it in the wheel modules | [NASA wheel-heater study](https://ntrs.nasa.gov/citations/20240004621). That is 65 W on average, for a polar night only |
| Deploying a new model | It must win in 95% of redraws of the held-out images | Our choice |

## Tested, and not tested

Tested on a Linux computer without a GPU: every command, with `--device CPU` for Blender's; Python 3.10 and
3.13; the Blender scripts in six versions from 4.2 to 5.3, run as Python modules, and `shadow_ruler check` in the
installed program, version 4.0; the shadow formula against adding up the Sun ray by ray, and against Blender; the
furnace against a stand-in for the Jetson's commands that repeats what real boards print.

**Not tested: a real Jetson, an RTX card, and Windows.** That is what the two `check` commands are for.

## Limits to state in the paper

- The heat is that of the Jetson module. The board around it uses a few more watts that the meter does not see:
  [one test on an Orin Nano](https://github.com/KedadsaChakib/LLMEnergyRoof/blob/a4318a97ed5405239ec0d05dcd20614910ccff9b/docs/archive/PHASE_2A_B0_ENERGY.md)
  found 19.4 W going into the board while the module's own meter said 15.7 W.
- **Most of the rover's heat is needed in its wheels.** Over 90% of NASA's 9,700 Wh keeps the wheel modules warm. A
  computer in the body can replace the other 970 Wh at most, about 6.5 W on average. To claim more, put a small
  computer in every wheel module (about 15 W each, if there are four) or carry the heat there. `report` prints both
  numbers.
- Scaling to a rover also assumes that a bigger module learns as many images per watt-hour. Measure one, or say so.
- **The camera has to know exactly where it is and where it points.** In the trial renders with bumps up to 10 mm,
  being 5 cm off along the ground, 1 cm in height or 0.1° in direction changed a reading by 6 mm at most. But 5 cm in
  height changed it by up to 58 mm, and 0.5° up or down often left nothing to read, or a reading up to 270 mm off.
  Two cases are far worse. On 20 mm bumps, even the small errors changed single readings by up to 64 mm. And with the
  Sun at 1.5° on ground that falls by 0.5°, just 0.1° up or down typically costs 80 mm. The straight sides of the
  shadows would show a rover that its aim is off; this code does not use them.
- The wall's top is straight and level, and the ground under wall and panel has the same slope.
- The panel has to be as tall as the wall is meant to be, because the camera looks where the panel's shadow ends. In
  test renders 2,048 pixels wide, every wall from 0.9 to 1.1 m was read beside the 1 m panel. Walls over 20% off
  their panel's height often gave no reading.
- **The whole strip has to be level, not just every 10 m of it.** Only bumps up to 10 m long are simulated. Ground
  that is just as bumpy in 10 m stretches, 10 mm on average, but also has swells up to 40 m long, raised the typical
  error from 16 to 26 mm with the panel, and from 8 to 23 mm without (100 scenes each in a faster simulation that
  is not part of this code).
- The ground has one point every 4 cm, so finer texture is left out. Adding 2 to 4 mm of it raised the typical error
  with the panel by 2 to 4 mm in a separate test.
- The real Sun is dimmer at its rim. With the panel that costs about 2 mm at most; without it, 3 to 5 mm on level
  ground.
- The soil's uneven brightness is worked out as if the ground were smooth. Giving every bump its own brightness,
  in 56 test renders, changed the typical error by less than 2 mm.
- All shadows here are computed. A lamp, a board and a tray of sand would test the idea for real.

## Before you submit

- The rules allow AI, but ask you to state and briefly describe its use, for code and analysis too. This code was
  written with an AI assistant. They also want the technical analysis to be the students' own work: go through
  the code until you can explain every step, make the measurements yourselves, and draw your own conclusions.
- Everything handed in must be anonymous. A link to this repository would show its owner, and every commit the
  name and e-mail address in your git settings. The files in `runs/` can contain your user name.
- Set the page margins to 0.75 inch and place the figures at their full width of 7 inches. Any smaller, and their
  text falls below the 11 pt that the rules ask for.
