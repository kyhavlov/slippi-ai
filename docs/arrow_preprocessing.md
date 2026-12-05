# Arrow preprocessing

From the project virtual environment with Rust nightly installed:

```sh
python -m pip install ./native/slpz
bash native/peppi/install.sh
```

The installer builds Peppi against pinned sources with the
[Slippi 3.20 post-frame fields](https://github.com/hohav/peppi/pull/74).

Arrow writes `ParsedArrow/` and records preprocessing progress in
`metadata.arrow.sqlite`. The same command adds the games to
[`corpus.sqlite`](corpus.md). Each Arrow record batch contains one trajectory.

`zstd` compresses the complete Arrow record batch. The shard footer carries
the frame schema and the record offsets. Use `ipc-zstd` to read typed columns
directly with a standard Arrow IPC reader.

Games store finalized Slippi frames in physical port order. The writer
requires the full observation schema regardless of model feature flags.
Demo exporters use
`slippi_db.demo_clips.add_native_clip` with captured MSL observations, executed
inputs, and a supervision bitmask per input. The loader builds perspectives and
delayed targets from those rows.

Enable the JAX feature block with
`config.embed.player.with_stored_fighter_state=True`. The frame schema stores
the original bits and an availability flag. Both leaders and Nana include stored state and velocities.
Legacy checkpoints leave the new feature off.
