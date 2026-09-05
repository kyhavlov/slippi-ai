"""Typed values shared by the Discordbot control and runtime layers."""

from __future__ import annotations

import dataclasses
import datetime as dt
import enum
from pathlib import Path
from typing import Any, Mapping, Optional


class SessionPhase(str, enum.Enum):
    RESERVED = 'reserved'
    LAUNCHING = 'launching'
    QUEUEING = 'queueing'
    PLAYING = 'playing'
    STOPPING = 'stopping'
    STOPPED = 'stopped'
    FAILED = 'failed'

    @property
    def terminal(self) -> bool:
        return self in (SessionPhase.STOPPED, SessionPhase.FAILED)


class MatchPhase(str, enum.Enum):
    MENU = 'menu'
    GAMEPLAY = 'gameplay'
    POSTGAME_DRAIN = 'postgame_drain'
    RESET_BARRIER = 'reset_barrier'


class ErrorCode(str, enum.Enum):
    VALIDATION = 'validation'
    CAPACITY = 'capacity'
    DUPLICATE_SESSION = 'duplicate_session'
    LAUNCH_TIMEOUT = 'launch_timeout'
    LAUNCH_FAILED = 'launch_failed'
    STOPPED_BY_USER = 'stopped_by_user'
    STOPPED_BY_ADMIN = 'stopped_by_admin'
    MENU_TIMEOUT = 'menu_timeout'
    STALL_TIMEOUT = 'stall_timeout'
    DOLPHIN_DISCONNECTED = 'dolphin_disconnected'
    WORKER_DIED = 'worker_died'
    INFERENCE_FAILED = 'inference_failed'
    INVARIANT = 'invariant_violation'
    SHUTDOWN = 'service_shutdown'
    UNKNOWN = 'unknown'


class PlaystyleKind(str, enum.Enum):
    DEFAULT = 'default'
    EXPLICIT = 'explicit'


@dataclasses.dataclass(frozen=True)
class UserRef:
    discord_id: int
    username: str


@dataclasses.dataclass(frozen=True)
class PlaystyleIntent:
    kind: PlaystyleKind
    name: Optional[str] = None

    @classmethod
    def default(cls) -> 'PlaystyleIntent':
        return cls(PlaystyleKind.DEFAULT)

    @classmethod
    def explicit(cls, name: str) -> 'PlaystyleIntent':
        name = name.strip()
        if not name:
            raise ValueError('Explicit playstyle name cannot be empty.')
        return cls(PlaystyleKind.EXPLICIT, name)


@dataclasses.dataclass(frozen=True)
class BotSpec:
    bot_slot: int
    character: str
    team: int
    playstyle: PlaystyleIntent
    resolved_playstyle: str
    account_path: Optional[str] = None
    slippi_port: Optional[int] = None


@dataclasses.dataclass(frozen=True)
class DelayPlan:
    policy_delay_frames: int
    online_delay_frames: int
    observation_delay_frames: int
    inference_pipeline_frames: int
    runahead_target_frames: int

    @classmethod
    def build(
        cls,
        policy_delay_frames: int,
        online_delay_frames: int,
        pipeline_frames: int = 1,
    ) -> 'DelayPlan':
        policy_delay_frames = int(policy_delay_frames)
        online_delay_frames = int(online_delay_frames)
        slack = policy_delay_frames - online_delay_frames
        if slack < 0:
            raise ValueError(
                f'online_delay_frames={online_delay_frames} exceeds '
                f'policy_delay_frames={policy_delay_frames}.')
        pipeline_frames = int(pipeline_frames)
        if not 0 <= pipeline_frames <= slack:
            raise ValueError(
                f'Policy delay {policy_delay_frames} cannot fit online delay '
                f'{online_delay_frames} plus {pipeline_frames} inference frames.')
        return cls(
            policy_delay_frames=policy_delay_frames,
            online_delay_frames=online_delay_frames,
            observation_delay_frames=slack - pipeline_frames,
            inference_pipeline_frames=pipeline_frames,
            runahead_target_frames=online_delay_frames,
        )

    def validate(self) -> None:
        values = dataclasses.astuple(self)
        if any(int(value) < 0 for value in values):
            raise ValueError(f'Delay values must be nonnegative: {self}')
        actual = (
            self.online_delay_frames
            + self.observation_delay_frames
            + self.inference_pipeline_frames
        )
        if actual != self.policy_delay_frames:
            raise ValueError(
                f'Delay plan sums to {actual}, expected '
                f'{self.policy_delay_frames}: {self}')


@dataclasses.dataclass(frozen=True)
class ModelDescriptor:
    model_id: str
    display_name: str
    path: str
    checkpoint_step: Optional[int]
    policy_delay_frames: int
    supported_characters: Optional[tuple[str, ...]]
    playstyles: tuple[str, ...]
    default_playstyle: str
    checkpoint_size_bytes: int = 0
    checkpoint_mtime_ns: int = 0
    checkpoint_ctime_ns: int = 0
    metadata: Mapping[str, Any] = dataclasses.field(
        default_factory=dict, repr=False, compare=False)

    @property
    def checkpoint_key(self) -> tuple[Any, ...]:
        return (
            self.model_id, self.path, self.checkpoint_step,
            self.policy_delay_frames, self.checkpoint_size_bytes,
            self.checkpoint_mtime_ns, self.checkpoint_ctime_ns,
        )


@dataclasses.dataclass(frozen=True)
class LaunchRequest:
    interaction_id: int
    user: UserRef
    connect_code: str
    model_id: str
    bot_specs: tuple[BotSpec, ...]


@dataclasses.dataclass(frozen=True)
class SessionError:
    code: ErrorCode
    user_message: str
    detail: str
    retryable: bool = False


@dataclasses.dataclass(frozen=True)
class WorkerSnapshot:
    bot_slot: int
    alive: bool
    menu: bool
    raw_frame: Optional[int] = None
    published_frame: Optional[int] = None
    player_order: tuple[int, ...] = ()
    wait_reason: Optional[str] = None
    wait_seconds: float = 0.0
    slippi_port: Optional[int] = None
    dolphin_pid: Optional[int] = None
    temp_dir: Optional[str] = None
    dolphin_log_path: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class SessionSnapshot:
    session_id: str
    interaction_id: int
    owner: UserRef
    connect_code: str
    phase: SessionPhase
    match_phase: MatchPhase
    created_at_utc: str
    age_seconds: float
    model_id: str
    pending_model_id: Optional[str]
    bot_specs: tuple[BotSpec, ...]
    delay_plan: DelayPlan
    pending_model_preparing: bool = False
    game_epoch: int = 0
    gameplay_frame: Optional[int] = None
    menu_frames: int = 0
    menu_seconds: float = 0.0
    seconds_since_activity: float = 0.0
    seconds_since_frame_advance: float = 0.0
    reset_waiting_slots: tuple[int, ...] = ()
    workers: tuple[WorkerSnapshot, ...] = ()
    runtime_log_path: Optional[str] = None
    terminal_error: Optional[SessionError] = None
    last_error: Optional[SessionError] = None


@dataclasses.dataclass(frozen=True)
class CapacitySnapshot:
    max_sessions: int
    reserved_sessions: int
    active_bots: int
    max_bots: Optional[int] = None

    @property
    def available_sessions(self) -> int:
        return max(0, self.max_sessions - self.reserved_sessions)

    @property
    def available_bots(self) -> Optional[int]:
        if self.max_bots is None:
            return None
        return max(0, self.max_bots - self.active_bots)


@dataclasses.dataclass(frozen=True)
class ServiceSnapshot:
    started_at_utc: str
    uptime_seconds: float
    catalog_version: int
    default_model_id: str
    capacity: CapacitySnapshot
    sessions: tuple[SessionSnapshot, ...]
    recent_sessions: tuple[SessionSnapshot, ...]
    process_id: Optional[int] = None
    config_hash: Optional[str] = None
    source_revision: Optional[str] = None
    source_dirty: Optional[bool] = None
    package_hash: Optional[str] = None


@dataclasses.dataclass(frozen=True)
class SessionEvent:
    sequence: int
    event_type: str
    wall_time_utc: str
    monotonic_s: float
    session_id: Optional[str]
    fields: Mapping[str, Any]


def utc_now_text() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def to_jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            field.name: to_jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value
