"""Finalized-frame and rollback-safe controller processing."""

from __future__ import annotations

import copy
import logging
from typing import Any, Optional

import melee
import numpy as np

from slippi_ai import controller_lib


class FinalizedDelayBuffer:
    """Publishes contiguous delayed frames only after Slippi finalizes them."""

    def __init__(self, delay_frames: int, max_frames: int = 300):
        if delay_frames < 0:
            raise ValueError(f'delay_frames must be nonnegative: {delay_frames}')
        if max_frames <= 0:
            raise ValueError(f'max_frames must be positive: {max_frames}')
        self.delay_frames = int(delay_frames)
        self.max_frames = int(max_frames)
        self._frames: dict[int, melee.GameState] = {}
        self._next_frame: Optional[int] = None
        self.last_live_frame: Optional[int] = None
        self.last_gap_after_frame: Optional[int] = None

    @property
    def next_frame(self) -> Optional[int]:
        return self._next_frame

    def clear(self) -> None:
        self._frames.clear()
        self._next_frame = None
        self.last_live_frame = None
        self.last_gap_after_frame = None

    def push(self, gamestate: melee.GameState) -> list[melee.GameState]:
        finalized = getattr(gamestate, 'finalized_frame', None)
        if finalized is None:
            return []

        frame = int(gamestate.frame)
        finalized = int(finalized)
        previous_live = self.last_live_frame
        if previous_live is not None and frame > previous_live + 1:
            self.last_gap_after_frame = previous_live
        self.last_live_frame = frame

        # A corrected duplicate replaces speculative data before publication.
        if self._next_frame is None:
            self._next_frame = frame
        if frame >= self._next_frame:
            self._frames[frame] = gamestate

        target = frame - self.delay_frames
        ready = []
        while (
            self._next_frame is not None
            and self._next_frame <= target
            and self._next_frame <= finalized
        ):
            next_state = self._frames.get(self._next_frame)
            if next_state is None:
                raise RuntimeError(
                    f'Finalized Slippstream frame {self._next_frame} is missing; '
                    f'live={frame} finalized={finalized} delay={self.delay_frames}.')
            next_state.custom['discordbot_delayed_finalized'] = True
            ready.append(next_state)
            del self._frames[self._next_frame]
            self._next_frame += 1

        if len(self._frames) > self.max_frames:
            raise RuntimeError(
                f'Finalized Slippstream history exceeded {self.max_frames} frames; '
                f'next={self._next_frame} live={frame} finalized={finalized}.')
        return ready


class InGameFrameProcessor:
    def __init__(self, bot_slot: int, observation_delay_frames: int):
        self.bot_slot = int(bot_slot)
        self.observation_delay_frames = int(observation_delay_frames)
        self.buffer = FinalizedDelayBuffer(self.observation_delay_frames)
        self.last_live_frame: Optional[int] = None
        self._last_logged_gap: Optional[int] = None
        self._last_lag_bucket: Optional[int] = None

    def set_delay(self, observation_delay_frames: int) -> None:
        delay = int(observation_delay_frames)
        if delay != self.observation_delay_frames:
            self.observation_delay_frames = delay
            self.buffer = FinalizedDelayBuffer(delay)
            self.last_live_frame = None

    def clear(self) -> None:
        self.buffer.clear()
        self.last_live_frame = None
        self._last_logged_gap = None
        self._last_lag_bucket = None

    def process(self, gamestate: melee.GameState) -> list[melee.GameState]:
        frame = int(gamestate.frame)
        if frame < 0:
            self.clear()
            gamestate.custom['discordbot_delayed_finalized'] = True
            return [gamestate]

        finalized = getattr(gamestate, 'finalized_frame', None)
        if finalized is None:
            raise RuntimeError(
                f'Gameplay frame lacks finalized metadata: '
                f'bot_slot={self.bot_slot} frame={frame}.')

        if self.last_live_frame is not None:
            if frame <= self.last_live_frame:
                logging.warning(
                    'discordbot.frame_rollback bot_slot=%s from=%s to=%s finalized=%s',
                    self.bot_slot, self.last_live_frame, frame, finalized)
            elif frame > self.last_live_frame + 1:
                logging.warning(
                    'discordbot.frame_gap bot_slot=%s from=%s to=%s skipped=%s finalized=%s',
                    self.bot_slot, self.last_live_frame, frame,
                    frame - self.last_live_frame - 1, finalized)
        self.last_live_frame = frame

        lag = frame - int(finalized)
        lag_bucket = lag // 5
        if lag >= 5 and lag_bucket != self._last_lag_bucket:
            logging.info(
                'discordbot.finalized_lag bot_slot=%s live=%s finalized=%s lag=%s delay=%s',
                self.bot_slot, frame, finalized, lag,
                self.observation_delay_frames)
            self._last_lag_bucket = lag_bucket

        published = self.buffer.push(gamestate)
        missing = self.buffer.last_gap_after_frame
        if missing is not None and missing != self._last_logged_gap:
            logging.warning(
                'discordbot.delayed_frame_missing bot_slot=%s after=%s next=%s live=%s finalized=%s',
                self.bot_slot, missing, self.buffer.next_frame, frame, finalized)
            self._last_logged_gap = missing
        return published


def _controller_scalar(value: Any) -> Any:
    return np.asarray(value).item()


def controller_fingerprint(controller_state: Any) -> tuple[Any, ...]:
    return (
        int(_controller_scalar(controller_lib.to_raw_axis(
            controller_state.main_stick.x))),
        int(_controller_scalar(controller_lib.to_raw_axis(
            controller_state.main_stick.y))),
        int(_controller_scalar(controller_lib.to_raw_axis(
            controller_state.c_stick.x))),
        int(_controller_scalar(controller_lib.to_raw_axis(
            controller_state.c_stick.y))),
        int(_controller_scalar(controller_lib.to_raw_trigger(
            controller_state.shoulder))),
        tuple(
            bool(_controller_scalar(getattr(controller_state.buttons, name)))
            for name in controller_state.buttons._fields
        ),
    )


class FrameActionCache:
    """Makes the controller output immutable for a bot/frame identity."""

    def __init__(self, max_frames: int = 512):
        self.max_frames = int(max_frames)
        self._actions: dict[
            tuple[int, int, int], tuple[tuple[Any, ...], Any]
        ] = {}
        self._last_conflict: dict[tuple[int, int], int] = {}

    def clear(self) -> None:
        self._actions.clear()
        self._last_conflict.clear()

    def action_for_frame(
        self,
        game_epoch: int,
        bot_slot: int,
        frame: int,
        action: Any,
    ) -> Any:
        if frame < 0:
            return action
        key = (int(game_epoch), int(bot_slot), int(frame))
        fingerprint = controller_fingerprint(action)
        cached = self._actions.get(key)
        if cached is not None:
            cached_fingerprint, cached_action = cached
            if cached_fingerprint != fingerprint:
                log_key = (int(game_epoch), int(bot_slot))
                last_frame = self._last_conflict.get(log_key, -1_000_000)
                if frame - last_frame >= 60:
                    self._last_conflict[log_key] = frame
                    logging.warning(
                        'discordbot.rollback_action_changed epoch=%s bot_slot=%s '
                        'frame=%s cached=%s proposed=%s',
                        game_epoch, bot_slot, frame, cached_fingerprint,
                        fingerprint)
            return copy.deepcopy(cached_action)

        self._actions[key] = (fingerprint, copy.deepcopy(action))
        minimum = frame - self.max_frames
        for stale in [
            cache_key for cache_key in self._actions
            if cache_key[0] == game_epoch
            and cache_key[1] == bot_slot
            and cache_key[2] < minimum
        ]:
            del self._actions[stale]
        return action
