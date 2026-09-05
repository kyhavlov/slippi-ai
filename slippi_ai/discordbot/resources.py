"""Atomic service-capacity reservations."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable, Sequence
import uuid

from slippi_ai import utils
from slippi_ai.discordbot.domain import CapacitySnapshot


class CapacityError(RuntimeError):
    pass


@dataclasses.dataclass
class CapacityLease:
    lease_id: str
    session_id: str
    bot_count: int
    account_paths: tuple[str, ...]
    slippi_ports: tuple[int, ...]
    _manager: 'ResourceManager' = dataclasses.field(repr=False)
    _released: bool = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._manager.release(self.lease_id)


class ResourceManager:
    def __init__(
        self,
        max_sessions: int,
        account_paths: Sequence[Path | str] = (),
        port_allocator: Callable[[int], Sequence[int]] = utils.find_open_udp_ports,
    ):
        if max_sessions <= 0:
            raise ValueError('max_sessions must be positive.')
        self.max_sessions = int(max_sessions)
        self.account_paths = tuple(str(Path(path)) for path in account_paths)
        self._port_allocator = port_allocator
        self._leases: dict[str, CapacityLease] = {}

    def reserve(self, session_id: str, bot_count: int) -> CapacityLease:
        if len(self._leases) >= self.max_sessions:
            raise CapacityError('No Discordbot session capacity is available.')
        if not 1 <= bot_count <= 3:
            raise CapacityError(f'bot_count must be between 1 and 3: {bot_count}')
        used_accounts = {
            account
            for lease in self._leases.values()
            for account in lease.account_paths
        }
        available_accounts = [
            account for account in self.account_paths
            if account not in used_accounts
        ]
        if self.account_paths and len(available_accounts) < bot_count:
            raise CapacityError(
                f'Need {bot_count} bot identities, but only '
                f'{len(available_accounts)} are available.')
        selected_accounts = tuple(
            available_accounts[-bot_count:] if self.account_paths else ())

        used_ports = {
            port
            for lease in self._leases.values()
            for port in lease.slippi_ports
        }
        selected_ports: list[int] = []
        try:
            for _ in range(8):
                needed = bot_count - len(selected_ports)
                if needed <= 0:
                    break
                for port in self._port_allocator(needed):
                    port = int(port)
                    if port not in used_ports and port not in selected_ports:
                        selected_ports.append(port)
                    if len(selected_ports) == bot_count:
                        break
        except Exception as exc:
            raise CapacityError('Slippi UDP port allocation failed.') from exc
        if len(selected_ports) != bot_count:
            raise CapacityError(
                f'Could not reserve {bot_count} distinct Slippi UDP ports.')

        lease_id = uuid.uuid4().hex
        lease = CapacityLease(
            lease_id,
            session_id,
            int(bot_count),
            selected_accounts,
            tuple(selected_ports),
            self,
        )
        self._leases[lease_id] = lease
        return lease

    def release(self, lease_id: str) -> None:
        self._leases.pop(lease_id, None)

    def snapshot(self) -> CapacitySnapshot:
        return CapacitySnapshot(
            max_sessions=self.max_sessions,
            reserved_sessions=len(self._leases),
            active_bots=sum(lease.bot_count for lease in self._leases.values()),
            max_bots=len(self.account_paths) if self.account_paths else None,
        )
