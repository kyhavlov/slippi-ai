# Slippi-AI (Doubles fork)

This is a fork of [vladfi1's original slippi-ai code](https://github.com/vladfi1/slippi-ai), with the architecture and training pipeline changed extensively and modified to support 2v2 in addition to 1v1.

## Run locally in Dolphin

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

## Acknowledgements

* Huge thanks to Fizzi for writing the fast-forward gecko code that significantly speeds up RL training, for providing most of the imitation training data in the form of anonymized ranked collections (link in the Slippi discord), and of course for giving us Slippi in the first place. Even prior to rollback netcode, slippi replays were what rekindled my interest in melee AI, and are what gave name to this repo.
* Big thanks also to [altf4](https://github.com/altf4) for creating the [libmelee](https://github.com/altf4/libmelee) interface to slippi dolphin, making melee AI development accessible to everyone.
* Thank you to the many players who have generously shared their replays.
* Finally, a big thank you to my dad for proving the computing hardware used to train phillip.

# Code Overview

Phillip is trained in two stages. In the first stage, it learns to imitate human play from a large dataset of slippi replays. The resulting imitation policy is ok, but makes a lot of mistakes. In the second stage, the imitation policy is refined by playing against itself with Reinforcement Learning. This results in much stronger agents that have their own style of play.

