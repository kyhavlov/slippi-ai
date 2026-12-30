"""Pure multi-Dolphin match lifecycle coordination."""

from __future__ import annotations

import dataclasses
from typing import Mapping, Optional

from slippi_ai.discordbot.domain import MatchPhase


@dataclasses.dataclass(frozen=True)
class DolphinFrame:
    bot_slot: int
    menu: bool
    frame: int
    needs_reset: bool
    player_order: tuple[int, ...] = ()
    disconnected: bool = False
    raw_frame: Optional[int] = None
    entering_code: bool = False


@dataclasses.dataclass(frozen=True)
class MatchTransition:
    advance_slots: tuple[int, ...] = ()
    gameplay_frames: Optional[Mapping[int, DolphinFrame]] = None
    entered_menu_slots: tuple[int, ...] = ()


class MatchCoordinator:
    """Keeps bot Dolphins in gameplay lockstep without menu deadlocks."""

    def __init__(self, bot_slots: tuple[int, ...]):
        if not bot_slots or len(set(bot_slots)) != len(bot_slots):
            raise ValueError(f'bot_slots must be nonempty and unique: {bot_slots}')
        self.bot_slots = tuple(bot_slots)
        self.phase = MatchPhase.MENU
        self.game_epoch = 0
        self._menu_frames = {slot: 0 for slot in self.bot_slots}
        self._menu_reached: set[int] = set()
        self._reset_frames: dict[int, DolphinFrame] = {}
        self._gameplay_frames: dict[int, DolphinFrame] = {}

    @property
    def wait_for_all(self) -> bool:
        return self.phase == MatchPhase.GAMEPLAY

    @property
    def menu_frames(self) -> int:
        return max(self._menu_frames.values(), default=0)

    @property
    def reset_waiting_slots(self) -> tuple[int, ...]:
        return tuple(
            slot for slot in self.bot_slots if slot in self._reset_frames)

    def accept(
        self,
        frames: Mapping[int, DolphinFrame],
    ) -> MatchTransition:
        unknown = set(frames) - set(self.bot_slots)
        if unknown:
            raise ValueError(f'Unknown bot slots: {sorted(unknown)}')

        if self.phase == MatchPhase.GAMEPLAY:
            if self._gameplay_frames.keys() & frames.keys():
                raise ValueError('A gameplay-held bot advanced unexpectedly.')
            self._gameplay_frames.update(frames)
            menu_slots = tuple(
                slot for slot, frame in self._gameplay_frames.items() if frame.menu)
            if not menu_slots:
                if len(self._gameplay_frames) != len(self.bot_slots):
                    return MatchTransition()
                gameplay = self._gameplay_frames
                self._gameplay_frames = {}
                return MatchTransition(gameplay_frames=gameplay)

            self.phase = MatchPhase.POSTGAME_DRAIN
            self._menu_reached = set(menu_slots)
            self._menu_frames = {
                slot: int(slot in self._menu_reached) for slot in self.bot_slots
            }
            # A menu response can precede the input flush needed for peers to
            # finish. Keep menu bots moving; hold only the next game's reset.
            advance = tuple(self._gameplay_frames)
            self._gameplay_frames.clear()
            if len(self._menu_reached) == len(self.bot_slots):
                self.phase = MatchPhase.MENU
            return MatchTransition(
                advance_slots=advance,
                entered_menu_slots=menu_slots,
            )

        advance = []
        for slot, frame in frames.items():
            if slot in self._reset_frames:
                raise ValueError(f'Reset-held bot {slot} advanced unexpectedly.')
            if frame.menu:
                self._menu_reached.add(slot)
                self._menu_frames[slot] += 1
                advance.append(slot)
            elif frame.needs_reset:
                self._reset_frames[slot] = frame
                self.phase = MatchPhase.RESET_BARRIER
            else:
                advance.append(slot)

        if (
            self.phase == MatchPhase.POSTGAME_DRAIN
            and len(self._menu_reached) == len(self.bot_slots)
        ):
            self.phase = MatchPhase.MENU

        if len(self._reset_frames) != len(self.bot_slots):
            return MatchTransition(advance_slots=tuple(advance))

        gameplay = {
            slot: self._reset_frames[slot] for slot in self.bot_slots
        }
        self._reset_frames.clear()
        self._menu_reached.clear()
        self._menu_frames = {slot: 0 for slot in self.bot_slots}
        self.phase = MatchPhase.GAMEPLAY
        self.game_epoch += 1
        return MatchTransition(gameplay_frames=gameplay)
