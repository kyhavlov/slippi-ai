from __future__ import annotations

import unittest
from unittest import mock
from multiprocessing import shared_memory

import numpy as np

from slippi_ai import controller_lib, utils
from slippi_ai.discordbot.inference.shared_memory import SharedExchange, SharedNestedSlot


class SharedExchangeTest(unittest.TestCase):
    def test_observation_rows_and_action_metadata_round_trip(self):
        exchange = SharedExchange.create(batch_size=2)
        attached = SharedExchange.attach(exchange.spec)
        try:
            source = utils.map_nt(
                lambda value: np.array(value[0], copy=True),
                exchange.observation_slots[0].value,
            )
            attached.observation_slots[0].write_row(1, source)
            attached.observation_slots[0].mark(7, 3, 99)
            exchange.observation_slots[0].validate(7, 3, 99)
            actual = exchange.observation_slots[0].read_row(1)
            self.assertTrue(np.array_equal(actual.stage, source.stage))

            action = controller_lib.neutral_controller([2])
            attached.action_slots[1].write(action)
            attached.action_slots[1].mark(8, 3, 99)
            exchange.action_slots[1].validate(8, 3, 99)
        finally:
            attached.close()
            exchange.close(unlink=True)

    def test_stale_generation_is_rejected(self):
        exchange = SharedExchange.create(batch_size=1)
        try:
            exchange.observation_slots[0].mark(2, 1, 4)
            with self.assertRaises(RuntimeError):
                exchange.observation_slots[0].validate(1, 1, 4)
        finally:
            exchange.close(unlink=True)

    def test_partial_allocation_is_unlinked(self):
        create = SharedNestedSlot.create
        names = []

        def fail_third(kind, batch_size):
            if len(names) == 2:
                raise OSError('allocation failed')
            slot, spec = create(kind, batch_size)
            names.append(spec.name)
            return slot, spec

        with mock.patch.object(SharedNestedSlot, 'create', side_effect=fail_third):
            with self.assertRaisesRegex(OSError, 'allocation failed'):
                SharedExchange.create(1, depth=3)
        for name in names:
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name)

    def test_partial_attachment_closes_handles_without_unlinking_owner(self):
        exchange = SharedExchange.create(1)
        attach = SharedNestedSlot.attach
        attached = []

        def fail_second(spec):
            if attached:
                raise OSError('attach failed')
            slot = attach(spec)
            slot.close = mock.Mock(wraps=slot.close)
            attached.append(slot)
            return slot

        try:
            with mock.patch.object(SharedNestedSlot, 'attach', side_effect=fail_second):
                with self.assertRaisesRegex(OSError, 'attach failed'):
                    SharedExchange.attach(exchange.spec)
            attached[0].close.assert_called_once()
            check = SharedExchange.attach(exchange.spec)
            check.close()
        finally:
            exchange.close(unlink=True)


if __name__ == '__main__':
    unittest.main()
