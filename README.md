# Slippi-AI (Doubles fork)

This is a fork of [vladfi1's original slippi-ai code](https://github.com/vladfi1/slippi-ai), with the architecture and training pipeline changed extensively and modified to support 2v2 in addition to 1v1.

## Play offline with Phillip Doubles

Plug your GameCube controller into port 1 of your adapter. By default,
you and your bot teammate on P4 face two bots on P2 and P3. Switch on
another port to let a friend join, or switch off P1 to watch four bots play.

1. Extract the whole launcher ZIP and open `SlippiDoubles.exe` on Windows or
   `SlippiDoubles` on Linux. No Python setup needed.
2. The launcher looks for [Slippi Dolphin](https://slippi.gg/) (3.7.0 or newer)
   and your Melee NTSC 1.02 ISO. Click **Browse** if it misses either one.
3. Under **Bot model**, choose a model and click **Download**. Pick the bots'
   characters, then click **Play doubles** when all three checks are green.

![Phillip Doubles ready to play with a human on P1 and Sheik on P4 against Fox and Peach](docs/phillip-doubles.png)

## Run from source

This project supports offline doubles with four bots. You need a policy
`checkpoint.pkl` file, your own Melee NTSC 1.02 ISO and an executable
Slippi Dolphin build. Only tested on Slippi 3.7.0 with Linux and an NVIDIA GPU.

Install Git, a C compiler, the Python 3.11 development headers, `netstat`
(from `net-tools`) and [uv](https://docs.astral.sh/uv/). Use a CUDA 12
compatible NVIDIA driver. From the repository root, create a dedicated
environment and build the controller extension once.

```bash
uv venv --python 3.11 .venv
source .venv/bin/activate
uv pip install -r requirements-dolphin.txt
python setup.py build_ext --inplace
```

The requirements pin my [libmelee fork](https://github.com/kyhavlov/libmelee)
that reads the live observations. This setup runs without the training
simulator, dataset or TensorFlow.

```bash
bash scripts/play_doubles.sh /path/to/policy.pkl /path/to/Slippi_Online-x86_64.AppImage /path/to/SSBM.iso
```

If the AppImage cannot mount, run it once with `--appimage-extract` and pass
the resulting `squashfs-root/AppRun` as the Dolphin executable.

Ports 1 and 4 face ports 2 and 3 in a Fox/Sheik mirror. All four use the same
untagged policy at temperature 0.75 with FP16 inference. The first match can
pause briefly while JAX compiles. Press Ctrl+C in the terminal to stop.
Append flags such as `--p4.character=MARTH` or `--dolphin.stage=BATTLEFIELD`
to change the matchup or stage. Use `CUDA_VISIBLE_DEVICES` to select a GPU.
