from slippi_ai import flag_utils
from slippi_ai.jax.train_policy import RuntimeConfig


def test_default_and_regular_numbered_saves():
  assert not RuntimeConfig().save_numbered(25_000)
  regular = RuntimeConfig(save_every_n_steps=25_000)
  assert regular.save_numbered(75_000)
  assert not regular.save_numbered(75_001)


def test_extra_saves_are_absolute():
  config = flag_utils.dataclass_from_dict(RuntimeConfig, dict(
      save_every_n_steps=100_000, extra_save_steps=[25_000, 50_000]))
  assert [s for s in range(5_000, 310_000, 5_000) if config.save_numbered(s)] == [
      25_000, 50_000, 100_000, 200_000, 300_000]
  assert RuntimeConfig(extra_save_steps=(7,)).save_numbered(7)
