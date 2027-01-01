# Phillip Doubles

Extract the ZIP to a writable location. Keep the executable and `_internal` together.

- On Windows, open `PhillipDoubles-Windows/SlippiDoubles.exe`.
- On Linux, open `PhillipDoubles-Linux/SlippiDoubles`.

The launcher checks your saved choices, Slippi Launcher's installation and
disc path, and Dolphin's configured game folders. Use **Browse** to override
either path. The disc check reads Melee's NTSC 1.02 header, so the file
doesn't need a particular name. The bots require Slippi Dolphin 3.7.0
or newer for fighter-specific data. Update Dolphin from Slippi Launcher
if the Dolphin row reports an older version.

Each session starts from your installed Slippi Dolphin configuration.
Dolphin uses your replay recording preference, save folder and monthly
subfolder setting. To change them, open Slippi Dolphin normally, save the
settings and start a new bot session.

The launcher runs Dolphin with a temporary profile so its controller ports,
background input, input timing, spectator connection and required Gecko codes
stay separate. Changes made in that session won't overwrite your normal
settings. Replays saved to your configured folder stay there.

The launcher checks a small Dropbox catalog on startup and remembers the
last valid list in `models/models.json` for offline use. Select a bot model
and click **Download**. The launcher verifies the file
against its SHA-256 and saves it in `models/` beside the executable for
offline use. You can also select **Open local file…** in the model menu.
When all three rows are green, click **Play doubles**. Hover over the
disabled button to see what's missing.

Hover over a stock icon under **Supported characters** to see the name.
Turn on a port's switch for a GameCube adapter or turn it off for a bot.
Use the matching adapter slots. P1 teams with P4 and P2 with P3. Choose
team colors with the swatches before Play. Picking the opposite team's
color swaps the colors. Four humans set up Team Battle manually in Dolphin
and can skip the model download. Four bots start automatically.

The bot menus stay available during play. A change moves that port's token
on the character select screen. During a match it takes effect next time
you reach character select. Sheik uses Zelda's slot and holds A during
stage selection. **End session** stops your game and keeps the launcher
open. Pausing the game keeps the bots connected. You can end the session
while paused. Closing the launcher also closes its Dolphin.

The first time you open the launcher, it
selects GPU if a test calculation works on DirectML (Windows) or CUDA (Linux).
If the check fails or takes over 10 seconds, it selects CPU. A manual
choice persists across launches. You can change it in **Inference**. Check
`launcher.log` in the extracted folder. It includes the actual provider and
Dolphin timing. A warning appears when the game stays below 59 FPS for
two consecutive 300-frame windows and repeated waits for bot inputs account
for at least half the shortfall from 60 FPS. The Linux launcher sends native
runtime and Dolphin messages to `native.log`. On Windows the receiver also
writes errors there. Use **End session** to change settings and start another
game.

### Reading input delivery logs

Every 300 gameplay frames and at the end of a session, **Input delivery**
compares each bot's final command with the input Slippi recorded on the next
frame. It checks physical buttons, the main stick, the C-stick and analog
shield pressure when L, R and Z are released. Human ports are excluded.

- **Mismatches** counts frames with a different input. **Changes missed**
  counts the subset where the bot tried to change its previous input.
- **Without inference wait** counts mismatches where the launcher didn't
  have to wait for a prediction before sending that input. An earlier stall
  can still affect later frames. The log includes the first affected frame,
  longest consecutive mismatch and which controls differed.
- A mismatch can mean late, missed or partially applied input. A dropped
  write that leaves the intended input unchanged is invisible. Missing
  samples and stock transitions are excluded from comparisons.

## Developer checks

The export environment needs the project's JAX dependencies plus
`jax2onnx==0.23.0`, `onnx==1.21.0` and ONNX Runtime 1.24.4. Only load trusted
checkpoints. The exporter supports untagged 19/4 looped policies with the
default custom_v1 controller. Check the result using a four-port replay.

```sh
python -m tests.check_onnx_directml
JAX_PLATFORMS=cpu python -m slippi_ai.jax.onnx_export policy.pkl model.onnx
JAX_PLATFORMS=cpu python -m scripts.verify_onnx policy.pkl model.onnx doubles.slp --frames 360
```

Build in a separate clean CPython 3.11 environment on the target OS with Tk,
Git and a C compiler. On Windows use x64 MSVC and append
`--crt "path/to/x64/Microsoft.VC143.CRT"` to the package command. On Linux
use a Python build linked to the system Tk and check that a Tk window opens.

```sh
python -m pip install -r requirements-onnx.txt pyinstaller==6.22.3
python setup.py build_ext --inplace
python -m scripts.play_onnx --model model.onnx --check
python -m scripts.package_onnx --check-model model.onnx
```

The build writes `dist/PhillipDoubles-Windows.zip` or `dist/PhillipDoubles-Linux.zip`.
Each ZIP contains one folder named after the package.

For a Windows release, also test each model with the packaged executable
on a DirectML device. The GPU detection probe only exercises a small ReLU.
The full model must initialize and run the three bot seats successfully.

```powershell
.\SlippiDoubles.exe --check --device directml --model .\model.onnx
```

Check `native.log` for the model step and DirectML provider. The exporter
flattens the batch dimensions of high-rank matrix multiplies for DirectML.
Older exports can pass GPU detection and fail when you press Play.

The smoke test uses an external model. The ZIP excludes weights, the
catalog, the emulator and the disc. Set `SLIPPI_DOUBLES_NO_AUDIO=1` for
launcher tests. Check cold and cached startup, controller activity,
character changes and closing during a game.

## Publishing another model

Download the current `models.json` from the Dropbox folder and keep the
previous version. Upload a trusted ONNX file, give that file its own Dropbox
view link with downloads enabled and run the following in the build environment.

```sh
python -m scripts.model_catalog models.json model.onnx new_model_id 'Display name' 'DROPBOX_VIEW_LINK'
```

The helper writes the file size, SHA-256 and supported characters from
the ONNX file into the local catalog. Use a unique lowercase identifier
for each new release. Review the changes, then replace the existing
`models.json` in Dropbox in place so its view link remains the same. Keep
that file and the linked models view-only. The catalog determines which
downloads the launcher trusts. Publishing a new entry makes it available
at the next launch without rebuilding either ZIP.
