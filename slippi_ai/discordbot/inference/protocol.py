"""Serializable contracts for shared model inference."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
from slippi_ai.controller_nerfs import Config as ExecutionConfig

from slippi_ai.discordbot.domain import DelayPlan, ModelDescriptor
from slippi_ai.discordbot.inference.shared_memory import (
    ActionToken,
    ExchangeSpec,
    ObservationToken,
)


@dataclasses.dataclass(frozen=True)
class PolicyRegistration:
    policy_session_id: str
    delay_plan: DelayPlan
    initial_action: Any
    controller_nerfs: ExecutionConfig = ExecutionConfig()


@dataclasses.dataclass(frozen=True)
class InferenceRequest:
    policy_session_id: str
    observation: ObservationToken
    action_slot: int
    action_generation: int
    needs_reset: np.ndarray


@dataclasses.dataclass(frozen=True)
class InferenceResult:
    action: ActionToken
    inference_ms: float


@dataclasses.dataclass(frozen=True)
class InitialAction:
    controller: Any
    game_epoch: int
    frame: int
    controller_nerfs: ExecutionConfig = ExecutionConfig()


@dataclasses.dataclass(frozen=True)
class RegisterPolicySession:
    policy_session_id: str
    model: ModelDescriptor
    playstyles: tuple[str, ...]
    exchange: ExchangeSpec
