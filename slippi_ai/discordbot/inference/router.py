"""Lazy lifecycle for the service's single GPU model process."""

from __future__ import annotations

import logging
import threading
from typing import Any

import ray

from slippi_ai.discordbot.config import ModelSettings
from slippi_ai.discordbot.domain import ModelDescriptor
from slippi_ai.discordbot.inference.model_host import (
    RemoteModelHost,
)


class InferenceRouter:
    def __init__(
        self,
        settings: ModelSettings,
        online_delay_frames: int,
        maximum_batch_size: int = 3,
    ):
        self.settings = settings
        self.online_delay_frames = int(online_delay_frames)
        self.maximum_batch_size = int(maximum_batch_size)
        self._host: Any = None
        self._loaded_models: set[tuple[Any, ...]] = set()
        self._lock = threading.RLock()

    def ensure_model(
        self,
        descriptor: ModelDescriptor,
        timeout_s: float | None = None,
    ) -> Any:
        signature = descriptor.checkpoint_key
        with self._lock:
            host = self._ensure_host()
            if signature in self._loaded_models:
                return host

        try:
            ray.get(host.warm_model.remote(descriptor), timeout=timeout_s)
        except BaseException as exc:
            with self._lock:
                if self._host is host:
                    self._host = None
                    self._loaded_models.clear()
            ray.kill(host, no_restart=True)
            if isinstance(exc, ray.exceptions.GetTimeoutError):
                raise TimeoutError(
                    f'Timed out loading GPU model {descriptor.model_id}.') from exc
            raise

        with self._lock:
            if self._host is not host:
                raise RuntimeError('GPU model host changed during model loading.')
            self._loaded_models.add(signature)
        return host

    def loaded_host(self, descriptor: ModelDescriptor) -> Any:
        signature = descriptor.checkpoint_key
        with self._lock:
            if self._host is None or signature not in self._loaded_models:
                raise RuntimeError(
                    f'Model {descriptor.model_id} is not loaded on the GPU.')
            return self._host

    def is_model_loaded(self, descriptor: ModelDescriptor) -> bool:
        with self._lock:
            return (
                self._host is not None
                and descriptor.checkpoint_key in self._loaded_models
            )

    def stats(self) -> list[dict[str, Any]]:
        with self._lock:
            host = self._host
        return [ray.get(host.stats.remote())] if host is not None else []

    def close(self) -> None:
        with self._lock:
            host = self._host
            self._host = None
            self._loaded_models.clear()
        if host is None:
            return
        try:
            ray.get(host.close.remote(), timeout=15)
        except Exception:
            logging.exception('Failed to close GPU model host')
        finally:
            ray.kill(host, no_restart=True)

    def _ensure_host(self) -> Any:
        if self._host is not None:
            return self._host
        logging.info('discordbot.model_host_start backend=gpu')
        self._host = RemoteModelHost.options(
            num_cpus=1,
            num_gpus=1,
            runtime_env={'env_vars': {'JAX_PLATFORMS': 'cuda'}},
        ).remote(
            online_delay_frames=self.online_delay_frames,
            compile=self.settings.compile,
            jit_compile=self.settings.jit_compile,
            sample_temperature=self.settings.sample_temperature,
            gpu_memory_limit_mb=self.settings.gpu_memory_limit_mb,
            maximum_batch_size=self.maximum_batch_size,
        )
        return self._host
