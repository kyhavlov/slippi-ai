import types
import unittest
from unittest import mock

from scripts import eval_doubles
from slippi_ai import dolphin, eval_lib


class FusedBackendTest(unittest.TestCase):
  def test_fused_worker_uses_detected_backend(self):
    for params, platform in (({}, 'jax'), ([], 'tf')):
      with self.subTest(platform=platform):
        state = dict(config={}, state=dict(policy=params))
        flags = {port: types.SimpleNamespace(value=dict(ai=dict(
            path='checkpoint.pkl', name=f'player{port}', platform='auto',
            async_inference=False))) for port in (1, 2, 3, 4)}
        agent = types.SimpleNamespace(batch_steps=1, delay=1)
        stop = RuntimeError('stop before starting Dolphin')
        with (mock.patch.object(eval_doubles, 'PLAYERS', flags),
              mock.patch.object(eval_doubles, 'DOLPHIN', types.SimpleNamespace(value=dict(online_delay=0))),
              mock.patch.object(eval_lib, 'load_state', return_value=state),
              mock.patch.object(eval_lib, 'build_delayed_agent', return_value=agent) as build,
              mock.patch.object(eval_lib, 'update_character'),
              mock.patch.object(dolphin.DolphinConfig, 'kwargs_from_flags', return_value={}),
              mock.patch.object(dolphin, 'Dolphin', side_effect=stop)):
          with self.assertRaisesRegex(RuntimeError, 'stop before starting Dolphin'):
            eval_doubles._run_fused_loop({p: dolphin.AI() for p in (1, 2, 3, 4)})
        build.assert_called_once()
        self.assertEqual(build.call_args.kwargs['platform'], platform)
        self.assertEqual(build.call_args.kwargs['threaded_inference'], platform == 'tf')
        self.assertEqual(build.call_args.kwargs['batch_size'], 4)


if __name__ == '__main__':
  unittest.main()
