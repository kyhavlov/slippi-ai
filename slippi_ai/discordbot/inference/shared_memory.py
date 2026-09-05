"""Bounded shared-memory transport for observations and controller actions."""

from __future__ import annotations

import dataclasses
from typing import Any, Sequence

import melee
import numpy as np
import tree

from slippi_ai import controller_lib, envs as env_lib, utils
from slippi_ai.shm_numpy import ShmArraySpec, ShmNumpyBuffer
from slippi_ai.types import Controller, Game


@dataclasses.dataclass(frozen=True)
class SlotSpec:
    name: str
    arrays: tuple[ShmArraySpec, ...]
    batch_size: int
    template_kind: str


@dataclasses.dataclass(frozen=True)
class ExchangeSpec:
    observations: tuple[SlotSpec, ...]
    actions: tuple[SlotSpec, ...]
    batch_size: int


@dataclasses.dataclass(frozen=True)
class ObservationToken:
    slot: int
    generation: int
    game_epoch: int
    frame: int


@dataclasses.dataclass(frozen=True)
class ActionToken:
    slot: int
    generation: int
    game_epoch: int
    frame: int


def _dummy_game(batch_size: int) -> Game:
    game = utils.map_nt(
        lambda dtype: np.zeros([batch_size], dtype=dtype),
        env_lib.reified_game,
    )
    game = game._replace(
        stage=np.full(
            [batch_size], melee.Stage.FINAL_DESTINATION.value, dtype=np.uint8),
        is_teams=np.full([batch_size], True, dtype=np.bool_),
        # Current live conversion does not emit optional FoD platform leaves.
        fod_platforms=(),
    )
    for player_name in ('p0', 'p1', 'p2', 'p3'):
        player = getattr(game, player_name)._replace(
            character=np.full(
                [batch_size], melee.Character.FOX.value, dtype=np.uint8),
            stocks_left=np.full([batch_size], 4, dtype=np.uint8),
            is_dead=np.full([batch_size], False, dtype=np.bool_),
        )
        game = game._replace(**{player_name: player})
    return game


def _template(kind: str, batch_size: int) -> Game | Controller:
    if kind == 'observation':
        return _dummy_game(batch_size)
    if kind == 'action':
        return controller_lib.neutral_controller([batch_size])
    raise ValueError(f'Unknown shared slot template kind: {kind}')


class SharedNestedSlot:
    def __init__(
        self,
        buffer: ShmNumpyBuffer,
        spec: SlotSpec,
    ):
        self._buffer = buffer
        self.spec = spec
        template = _template(spec.template_kind, spec.batch_size)
        self._value_arrays = [
            buffer.array(array.key)
            for array in spec.arrays
            if array.key.startswith('value.')
        ]
        self.value = tree.unflatten_as(template, self._value_arrays)
        self.generation = buffer.array('meta.generation')
        self.game_epoch = buffer.array('meta.game_epoch')
        self.frame = buffer.array('meta.frame')

    @classmethod
    def create(cls, kind: str, batch_size: int) -> tuple['SharedNestedSlot', SlotSpec]:
        template = _template(kind, batch_size)
        arrays = tuple(
            ShmArraySpec(
                key=f'value.{index}',
                dtype=np.asarray(value).dtype,
                shape=np.asarray(value).shape,
            )
            for index, value in enumerate(tree.flatten(template))
        ) + (
            ShmArraySpec('meta.generation', np.dtype(np.int64), ()),
            ShmArraySpec('meta.game_epoch', np.dtype(np.int64), ()),
            ShmArraySpec('meta.frame', np.dtype(np.int64), ()),
        )
        buffer = ShmNumpyBuffer.create(arrays)
        spec = SlotSpec(
            name=buffer.name,
            arrays=arrays,
            batch_size=batch_size,
            template_kind=kind,
        )
        return cls(buffer, spec), spec

    @classmethod
    def attach(cls, spec: SlotSpec) -> 'SharedNestedSlot':
        return cls(ShmNumpyBuffer.attach(spec.name, spec.arrays), spec)

    def write(self, value: Any) -> None:
        source_arrays = tree.flatten(value)
        if len(source_arrays) != len(self._value_arrays):
            raise ValueError(
                f'Shared {self.spec.template_kind} expected '
                f'{len(self._value_arrays)} leaves, got {len(source_arrays)}.')
        for destination, source in zip(self._value_arrays, source_arrays):
            source = np.asarray(source)
            if source.shape != destination.shape or source.dtype != destination.dtype:
                raise ValueError(
                    f'Shared {self.spec.template_kind} mismatch: expected '
                    f'{destination.shape}/{destination.dtype}, got '
                    f'{source.shape}/{source.dtype}.')
            np.copyto(destination, source)

    def write_row(self, row: int, value: Any) -> None:
        if not 0 <= row < self.spec.batch_size:
            raise ValueError(f'Row {row} outside batch size {self.spec.batch_size}.')
        source_arrays = tree.flatten(value)
        if len(source_arrays) != len(self._value_arrays):
            raise ValueError(
                f'Shared row expected {len(self._value_arrays)} leaves, '
                f'got {len(source_arrays)}.')
        for destination, source in zip(self._value_arrays, source_arrays):
            source = np.asarray(source)
            expected_shape = destination.shape[1:]
            if source.shape != expected_shape or source.dtype != destination.dtype:
                raise ValueError(
                    f'Shared row mismatch: expected '
                    f'{expected_shape}/{destination.dtype}, got '
                    f'{source.shape}/{source.dtype}.')
            destination[row] = source

    def read_row(self, row: int) -> Any:
        return utils.map_nt(lambda value: np.array(value[row], copy=True), self.value)

    def mark(self, generation: int, game_epoch: int, frame: int) -> None:
        self.generation[...] = int(generation)
        self.game_epoch[...] = int(game_epoch)
        self.frame[...] = int(frame)

    def validate(self, generation: int, game_epoch: int, frame: int) -> None:
        actual = (
            int(self.generation), int(self.game_epoch), int(self.frame))
        expected = (int(generation), int(game_epoch), int(frame))
        if actual != expected:
            raise RuntimeError(
                f'Stale shared {self.spec.template_kind} slot: '
                f'expected {expected}, got {actual}.')

    def close(self) -> None:
        self._buffer.close()

    def unlink(self) -> None:
        self._buffer.unlink()


class SharedExchange:
    def __init__(
        self,
        observation_slots: Sequence[SharedNestedSlot],
        action_slots: Sequence[SharedNestedSlot],
        spec: ExchangeSpec,
    ):
        self.observation_slots = list(observation_slots)
        self.action_slots = list(action_slots)
        self.spec = spec

    @classmethod
    def create(cls, batch_size: int, depth: int = 2) -> 'SharedExchange':
        if batch_size <= 0:
            raise ValueError('batch_size must be positive.')
        if depth <= 0:
            raise ValueError('depth must be positive.')
        observations = []
        actions = []
        try:
            for _ in range(depth):
                observations.append(SharedNestedSlot.create('observation', batch_size))
            for _ in range(depth):
                actions.append(SharedNestedSlot.create('action', batch_size))
        except BaseException:
            for slot, _ in (*observations, *actions):
                slot.close()
                try:
                    slot.unlink()
                except FileNotFoundError:
                    pass
            raise
        spec = ExchangeSpec(
            observations=tuple(spec for _, spec in observations),
            actions=tuple(spec for _, spec in actions),
            batch_size=batch_size,
        )
        return cls(
            [slot for slot, _ in observations],
            [slot for slot, _ in actions],
            spec,
        )

    @classmethod
    def attach(cls, spec: ExchangeSpec) -> 'SharedExchange':
        observations = []
        actions = []
        try:
            for slot in spec.observations:
                observations.append(SharedNestedSlot.attach(slot))
            for slot in spec.actions:
                actions.append(SharedNestedSlot.attach(slot))
        except BaseException:
            for slot in (*observations, *actions):
                slot.close()
            raise
        return cls(observations, actions, spec)

    def close(self, unlink: bool = False) -> None:
        slots = [*self.observation_slots, *self.action_slots]
        for slot in slots:
            slot.close()
        if unlink:
            for slot in slots:
                try:
                    slot.unlink()
                except FileNotFoundError:
                    pass
