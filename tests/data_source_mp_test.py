import queue
import tempfile
import threading
import pyarrow as pa
import pyarrow.parquet as pq
import unittest
from unittest import mock

import numpy as np

from slippi_ai import data, types, utils


class UnpicklableCatalog(list):
  def __reduce_ex__(self, protocol):
    raise AssertionError('The full replay catalog must not be sent to workers')


def batch(worker, chunk, size):
  game = types._zeros_for_type(types.Game, 3)
  game = utils.map_nt(lambda x: np.broadcast_to(x, (size, *x.shape)).copy(), game)
  game.p0.x[:] = worker
  game.p0.y[:] = chunk
  reset = np.full((size, 3), False)
  reset[:, 0] = chunk == 0
  frames = data.Frames(data.StateAction(game, game.p0.controller, np.zeros((size, 3), np.int32)),
                       reset, np.zeros((size, 2), np.float32))
  return data.Batch(frames, np.full(size, chunk), ())


class DataSourceMPTest(unittest.TestCase):
  def test_scheduler_streams_tasks_without_materializing_an_epoch(self):
    source = data.DataSourceMP.__new__(data.DataSourceMP)
    source._closed = True
    source._scheduler_stop = threading.Event()
    source._total_replays = 3_000_000
    requested = []
    def stream():
      for index in range(4):
        requested.append(index)
        yield index
      raise AssertionError('Scheduler read beyond the requested tasks')
    source._scheduler_iter = stream()
    tasks = []
    def put(task, timeout):
      tasks.append(task)
      if len(tasks) == 4:
        source._scheduler_stop.set()
    source.task_queue = mock.Mock(put=put)
    source._scheduler_loop()
    self.assertEqual(requested, [0, 1, 2, 3])
    self.assertEqual([task.epoch_progress for task in tasks],
                     [i / 3_000_000 for i in range(1, 5)])

  def source(self):
    source = data.DataSourceMP.__new__(data.DataSourceMP)
    source._closed = True  # This fixture owns queues, not actual child processes.
    source.batch_size = 3
    source._process_sizes = {0: 2, 1: 1}
    source._batch_queues = [queue.Queue(), queue.Queue()]
    source._processes = [mock.Mock(), mock.Mock()]
    source._global_batch_counter = 0
    return source

  def test_workers_keep_lanes_with_uneven_shards_and_faster_producer(self):
    source = self.source()
    for worker, size in source._process_sizes.items():
      for chunk in range(3):
        source._batch_queues[worker].put((worker, batch(worker, chunk, size), float(chunk)))
    for chunk in range(3):
      combined, epoch = next(source)
      np.testing.assert_array_equal(combined.frames.state_action.state.p0.x[:, 0], [0, 0, 1])
      np.testing.assert_array_equal(combined.frames.state_action.state.p0.y[:, 0], [chunk]*3)
      np.testing.assert_array_equal(combined.frames.is_resetting[:, 0], [chunk == 0]*3)
      self.assertEqual(epoch, chunk)

  def test_worker_exit_and_missing_result_raise_instead_of_waiting_forever(self):
    source = self.source()
    source._batch_queues[0].put((0, None, None))
    with self.assertRaisesRegex(RuntimeError, 'worker 0'):
      next(source)
    source._batch_queues[0] = mock.Mock()
    source._batch_queues[0].get.side_effect = queue.Empty
    source._processes[0].is_alive.return_value = False
    with self.assertRaisesRegex(RuntimeError, 'worker 0'):
      next(source)

  def test_prefetch_close_unblocks_pending_source_read(self):
    class BlockingSource:
      def __init__(self):
        self.reading = threading.Event()
        self.closed = threading.Event()
      def __next__(self):
        self.reading.set()
        self.closed.wait()
        raise StopIteration
      def close(self):
        self.closed.set()
    source = BlockingSource()
    prefetch = data.PrefetchDataIterator(source)
    self.assertTrue(source.reading.wait(timeout=1))
    prefetch.close()
    self.assertFalse(prefetch._worker.is_alive())

  def test_real_spawn_workers_preserve_overlap_and_close_with_prefetch(self):
    game = types._zeros_for_type(types.Game, 30)
    for i in range(4):
      player = getattr(game, f'p{i}')
      player.stocks_left[:] = 4
      player.action[:] = 20
      player.y[:] = np.arange(30)
    rows = [types.nt_to_nest(utils.map_nt(lambda x: x[t].item(), game)) for t in range(30)]
    with tempfile.TemporaryDirectory() as directory:
      path = directory + '/game.parquet'
      pq.write_table(pa.table({'root': pa.array(rows, type=types.GAME_TYPE)}), path)
      player = data.PlayerMeta(2, 'test', 0)
      meta = data.ReplayMeta(player, player, player, player, 2, '0' * 32)
      replay = data.ReplayInfo(path, 0, 1, 'test', meta)
      source = data.DataSourceMP(replays=UnpicklableCatalog([replay]), batch_size=3, num_processes=2,
                                unroll_length=4, extra_frames=3, compressed=False)
      wrapped = data.PrefetchDataIterator(source, 1)
      try:
        first, first_epoch = next(wrapped)
        second, second_epoch = next(wrapped)
        self.assertGreater(first_epoch, 0)
        self.assertGreaterEqual(second_epoch, first_epoch)
        np.testing.assert_array_equal(first.frames.state_action.state.p0.y[:, 4:],
                                      second.frames.state_action.state.p0.y[:, :3])
        self.assertTrue(first.frames.is_resetting[:, 0].all())
        self.assertFalse(second.frames.is_resetting.any())
      finally:
        wrapped.close()
        source.close()
      self.assertFalse(any(p.is_alive() for p in source._processes))
      wrapped._worker.join(timeout=2)
      self.assertFalse(wrapped._worker.is_alive())


if __name__ == '__main__':
  unittest.main()
