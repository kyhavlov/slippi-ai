"""TensorFlow model process with per-session recurrent state."""

from __future__ import annotations

import dataclasses
import gc
import logging
import os
from pathlib import Path
import time
from typing import Any, Optional

import numpy as np
import ray

from slippi_ai.discordbot.domain import DelayPlan, ModelDescriptor
from slippi_ai.discordbot.inference.protocol import (
    InferenceRequest,
    InferenceResult,
    PolicyRegistration,
    RegisterPolicySession,
)
from slippi_ai.discordbot.inference.shared_memory import ActionToken, SharedExchange


@dataclasses.dataclass
class _PolicyState:
    exchange: SharedExchange
    model_key: tuple[Any, ...]
    runner: Any
    hidden_state: Any
    previous_controller: Any
    name_code: np.ndarray
    actual_batch_size: int


@dataclasses.dataclass
class _LoadedModel:
    descriptor: ModelDescriptor
    delay_plan: DelayPlan
    policy: Any
    state: dict[str, Any]
    runner: Any = None
    registered_sessions: int = 0


def _validate_checkpoint_identity(descriptor: ModelDescriptor) -> None:
    expected = (
        descriptor.checkpoint_size_bytes,
        descriptor.checkpoint_mtime_ns,
        descriptor.checkpoint_ctime_ns,
    )
    if expected == (0, 0, 0):
        return
    stat = Path(descriptor.path).stat()
    actual = (int(stat.st_size), int(stat.st_mtime_ns), int(stat.st_ctime_ns))
    if actual != expected:
        raise RuntimeError(
            f'Checkpoint {descriptor.model_id} changed after catalog scan; '
            'reload the model catalog before using it.')


class TensorFlowModelHost:
    """Owns lazily loaded GPU models and per-session recurrent state."""

    def __init__(
        self,
        online_delay_frames: int,
        compile: bool,
        jit_compile: bool,
        sample_temperature: float,
        gpu_memory_limit_mb: Optional[int],
        maximum_batch_size: int,
    ):
        self._online_delay_frames = int(online_delay_frames)
        self._compile = bool(compile)
        self._jit_compile = bool(jit_compile)
        self._sample_temperature = float(sample_temperature)
        self._maximum_batch_size = int(maximum_batch_size)
        if self._maximum_batch_size <= 0:
            raise ValueError('maximum_batch_size must be positive.')
        self._closed = False
        self._models: dict[tuple[Any, ...], _LoadedModel] = {}
        self._sessions: dict[str, _PolicyState] = {}
        self._batches_processed = 0
        self._max_batch_size = 0

        self._configure_gpu_limit(gpu_memory_limit_mb)

    def _configure_gpu_limit(self, memory_limit_mb: Optional[int]) -> None:
        if memory_limit_mb is None:
            return
        if memory_limit_mb <= 0:
            raise ValueError('gpu_memory_limit_mb must be positive.')
        import tensorflow as tf

        gpus = tf.config.list_physical_devices('GPU')
        if not gpus:
            raise RuntimeError(
                'The Discordbot GPU model host has no visible GPU.')
        config = [tf.config.LogicalDeviceConfiguration(
            memory_limit=int(memory_limit_mb))]
        for gpu in gpus:
            tf.config.set_logical_device_configuration(gpu, config)

    def load_model(self, descriptor: ModelDescriptor) -> dict[str, Any]:
        from slippi_ai import eval_lib, saving

        if self._closed:
            raise RuntimeError('Model host is closed.')
        key = descriptor.checkpoint_key
        existing = self._models.get(key)
        if existing is not None:
            return self._model_stats(existing)

        started = time.perf_counter()
        _validate_checkpoint_identity(descriptor)
        loaded_state = eval_lib.load_state(path=descriptor.path)
        _validate_checkpoint_identity(descriptor)
        policy = saving.load_policy_from_state(loaded_state)
        state = {
            key: loaded_state[key]
            for key in ('config', 'name_map', 'rl_config', 'agent_config')
            if key in loaded_state
        }
        delay_plan = DelayPlan.build(
            descriptor.policy_delay_frames,
            self._online_delay_frames,
            pipeline_frames=1,
        )
        delay_plan.validate()
        model = _LoadedModel(descriptor, delay_plan, policy, state)
        self._models[key] = model
        del loaded_state
        gc.collect()
        logging.info(
            'discordbot.model_loaded model=%s seconds=%.3f delay=%s',
            descriptor.model_id,
            time.perf_counter() - started,
            delay_plan,
        )
        return self._model_stats(model)

    def warm_model(self, descriptor: ModelDescriptor) -> dict[str, Any]:
        """Load a model and compile the only GPU batch shape used at runtime."""
        model = self._models.get(descriptor.checkpoint_key)
        if model is None:
            self.load_model(descriptor)
            model = self._models[descriptor.checkpoint_key]
        if model.runner is None:
            self._warm_runner(model)
        return self._model_stats(model)

    def register(self, request: RegisterPolicySession) -> PolicyRegistration:
        from slippi_ai import embed, eval_lib

        if self._closed:
            raise RuntimeError('Model host is closed.')
        if request.policy_session_id in self._sessions:
            raise ValueError(
                f'Policy session already registered: {request.policy_session_id}')
        if len(request.playstyles) != request.exchange.batch_size:
            raise ValueError('Playstyle count does not match exchange batch size.')

        model = self._models.get(request.model.checkpoint_key)
        if model is None:
            raise RuntimeError(
                f'GPU model {request.model.model_id} was not loaded before use.')

        name_codes = [
            eval_lib.get_name_code(model.state, name)
            for name in request.playstyles
        ]
        actual_batch_size = len(name_codes)
        runner_batch_size = self._maximum_batch_size
        if not 1 <= actual_batch_size <= runner_batch_size:
            raise ValueError(
                f'Batch size {actual_batch_size} is outside 1..{runner_batch_size}.')
        if model.runner is None:
            raise RuntimeError(
                f'GPU model {request.model.model_id} batch {runner_batch_size} '
                'was not warmed before use.')
        exchange = SharedExchange.attach(request.exchange)
        try:
            initial = eval_lib.dummy_sample_outputs(
                model.policy.controller_embedding,
                [runner_batch_size],
            )
            initial_action = self._slice_batch(
                model.policy.controller_embedding.decode(
                    initial.controller_state),
                actual_batch_size,
            )
        except BaseException:
            exchange.close()
            raise

        self._sessions[request.policy_session_id] = _PolicyState(
            exchange=exchange,
            model_key=request.model.checkpoint_key,
            runner=model.runner,
            hidden_state=model.policy.initial_state(runner_batch_size),
            previous_controller=initial.controller_state,
            name_code=self._pad_name_codes(
                name_codes,
                runner_batch_size,
                eval_lib.get_name_code(
                    model.state, model.descriptor.default_playstyle),
                embed.NAME_DTYPE,
            ),
            actual_batch_size=actual_batch_size,
        )
        model.registered_sessions += 1
        return PolicyRegistration(
            policy_session_id=request.policy_session_id,
            delay_plan=model.delay_plan,
            initial_action=initial_action,
        )

    def infer(self, request: InferenceRequest) -> InferenceResult:
        from slippi_ai import embed, utils

        if self._closed:
            raise RuntimeError('Model host is closed.')
        session = self._sessions.get(request.policy_session_id)
        if session is None:
            raise ValueError(f'Unknown policy session: {request.policy_session_id}')
        observation = session.exchange.observation_slots[request.observation.slot]
        observation.validate(
            request.observation.generation,
            request.observation.game_epoch,
            request.observation.frame,
        )
        needs_reset = np.asarray(request.needs_reset, dtype=np.bool_)
        if needs_reset.shape != (session.actual_batch_size,):
            raise ValueError(
                f'needs_reset shape {needs_reset.shape} does not match '
                f'batch {session.actual_batch_size}.')

        started = time.perf_counter()
        model = self._models[session.model_key]
        game = model.policy.embed_game.from_state(observation.value)
        runner_batch_size = len(session.name_code)
        game = self._pad_batch(game, session.actual_batch_size, runner_batch_size)
        if session.actual_batch_size < runner_batch_size:
            needs_reset = np.concatenate((
                needs_reset,
                np.ones(
                    runner_batch_size - session.actual_batch_size,
                    dtype=np.bool_,
                ),
            ))
        state_action = embed.StateAction(
            state=game,
            action=session.previous_controller,
            name=session.name_code,
        )
        outputs, session.hidden_state = session.runner(
            state_action,
            session.hidden_state,
            needs_reset,
        )
        session.previous_controller = outputs.controller_state
        outputs = utils.map_single_structure(lambda value: value.numpy(), outputs)
        decoded = self._slice_batch(
            model.policy.controller_embedding.decode(outputs.controller_state),
            session.actual_batch_size,
        )
        action = session.exchange.action_slots[request.action_slot]
        action.write(decoded)
        action.mark(
            request.action_generation,
            request.observation.game_epoch,
            request.observation.frame,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        self._batches_processed += 1
        self._max_batch_size = max(
            self._max_batch_size, session.actual_batch_size)
        return InferenceResult(
            action=ActionToken(
                slot=request.action_slot,
                generation=request.action_generation,
                game_epoch=request.observation.game_epoch,
                frame=request.observation.frame,
            ),
            inference_ms=elapsed_ms,
        )

    def unregister(self, policy_session_id: str) -> None:
        session = self._sessions.pop(policy_session_id, None)
        if session is not None:
            session.exchange.close()
            self._models[session.model_key].registered_sessions -= 1

    def stats(self) -> dict[str, Any]:
        return {
            'process_id': os.getpid(),
            'loaded_models': [
                self._model_stats(model)
                for model in self._models.values()
            ],
            'registered_sessions': len(self._sessions),
            'batches_processed': self._batches_processed,
            'maximum_batch_size': self._max_batch_size,
            'configured_maximum_batch_size': self._maximum_batch_size,
        }

    def close(self) -> None:
        self._closed = True
        for policy_session_id in list(self._sessions):
            self.unregister(policy_session_id)
        self._models.clear()
        gc.collect()

    def _model_stats(self, model: _LoadedModel) -> dict[str, Any]:
        return {
            'model_id': model.descriptor.model_id,
            'policy_delay_frames': model.descriptor.policy_delay_frames,
            'registered_sessions': model.registered_sessions,
            'compiled_batch_sizes': (
                [self._maximum_batch_size] if model.runner is not None else []),
        }

    def _warm_runner(self, model: _LoadedModel) -> None:
        from slippi_ai import eval_lib

        batch_size = self._maximum_batch_size
        name_codes = [eval_lib.get_name_code(
            model.state, model.descriptor.default_playstyle)] * batch_size
        compile_agent = eval_lib.BasicAgent(
            policy=model.policy,
            batch_size=batch_size,
            name_code=name_codes,
            sample_kwargs={'temperature': self._sample_temperature},
            compile=self._compile,
            jit_compile=self._jit_compile,
            run_on_cpu=False,
        )
        started = time.perf_counter()
        compile_agent.warmup()
        model.runner = compile_agent._sample
        logging.info(
            'discordbot.model_compiled model=%s batch=%s seconds=%.3f',
            model.descriptor.model_id,
            batch_size,
            time.perf_counter() - started,
        )

    @staticmethod
    def _pad_name_codes(
        name_codes: list[int],
        batch_size: int,
        padding_code: int,
        dtype: Any,
    ) -> np.ndarray:
        values = [*name_codes, *([padding_code] * (batch_size - len(name_codes)))]
        return np.asarray(values, dtype=dtype)

    @staticmethod
    def _pad_batch(value: Any, actual: int, target: int) -> Any:
        from slippi_ai import utils

        if actual == target:
            return value

        def pad(array):
            array = np.asarray(array)
            if array.shape[0] != actual:
                raise ValueError(
                    f'Embedded batch leaf has shape {array.shape}; expected '
                    f'leading dimension {actual}.')
            padding = [(0, target - actual), *([(0, 0)] * (array.ndim - 1))]
            return np.pad(array, padding)

        return utils.map_single_structure(pad, value)

    @staticmethod
    def _slice_batch(value: Any, batch_size: int) -> Any:
        from slippi_ai import utils

        return utils.map_single_structure(
            lambda array: np.asarray(array)[:batch_size], value)


RemoteTensorFlowModelHost = ray.remote(
    num_cpus=1,
    max_concurrency=1,
)(TensorFlowModelHost)
