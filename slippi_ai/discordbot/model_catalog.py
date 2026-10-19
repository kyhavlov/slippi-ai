"""Immutable model catalog and model-aware selection rules."""

from __future__ import annotations

import copy
import dataclasses
import gc
import logging
import os
from pathlib import Path
import pickle
from typing import Any, Iterable, Mapping, Optional

import ray

from slippi_ai import data as data_lib
from slippi_ai import nametags, saving
from slippi_ai.discordbot.config import ModelSettings
from slippi_ai.discordbot.domain import (
    BotSpec,
    ModelDescriptor,
    PlaystyleIntent,
    PlaystyleKind,
)


DEFAULT_PLAYSTYLE_SENTINEL = '__DEFAULT__'
METADATA_CACHE_VERSION = 4


class ModelCatalogError(ValueError):
    pass


@dataclasses.dataclass(frozen=True)
class CatalogCandidate:
    models: Mapping[str, ModelDescriptor]
    errors: Mapping[str, str]


def _stat_signature(stat: Any) -> tuple[int, int, int]:
    return (
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )


def _deduplicate_names(names: Iterable[str]) -> tuple[str, ...]:
    result = []
    seen = set()
    for name in names:
        if not isinstance(name, str) or not name.strip():
            continue
        key = nametags.normalize_name(name).lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(name)
    return tuple(result)


class _MetadataLoader:
    """Loads heavyweight pickle files outside the Discord process."""

    def __init__(self, cache_path: Optional[str] = None):
        self._cache_path = Path(cache_path) if cache_path else None
        self._cache: dict[str, dict[str, Any]] = {}
        if self._cache_path is not None and self._cache_path.is_file():
            try:
                with self._cache_path.open('rb') as source:
                    cached = pickle.load(source)
                if (
                    isinstance(cached, dict)
                    and cached.get('version') == METADATA_CACHE_VERSION
                    and isinstance(cached.get('entries'), dict)
                ):
                    self._cache = cached['entries']
            except Exception:
                logging.exception(
                    'Ignoring unreadable Discordbot model metadata cache: %s',
                    self._cache_path,
                )

    def load_many(self, paths: tuple[str, ...]) -> dict[str, Any]:
        records: dict[str, dict[str, Any]] = {}
        errors: dict[str, str] = {}
        changed = False
        requested = set(paths)
        for stale_path in set(self._cache) - requested:
            del self._cache[stale_path]
            changed = True

        for raw_path in paths:
            path = Path(raw_path)
            try:
                for _ in range(3):
                    signature = _stat_signature(path.stat())
                    cached = self._cache.get(raw_path)
                    if cached is not None and cached.get('signature') == signature:
                        metadata = copy.deepcopy(cached['metadata'])
                    else:
                        with path.open('rb') as checkpoint:
                            opened_signature = _stat_signature(
                                os.fstat(checkpoint.fileno()))
                            state = saving.CheckpointUnpickler(checkpoint).load()
                        if opened_signature != signature:
                            del state
                            continue
                        metadata = self._extract_metadata(state)
                        del state
                        gc.collect()

                    if _stat_signature(path.stat()) != signature:
                        continue
                    if cached is None or cached.get('signature') != signature:
                        self._cache[raw_path] = {
                            'signature': signature,
                            'metadata': copy.deepcopy(metadata),
                        }
                        changed = True
                    break
                else:
                    raise RuntimeError(
                        'Checkpoint changed repeatedly while reading metadata.')
                if metadata['backend'] != 'jax':
                    raise ValueError(
                        'Export legacy checkpoints with scripts/convert_tf_checkpoint_to_jax.py '
                        '--policy-only before adding them to Discordbot.')
                records[raw_path] = {
                    'metadata': metadata,
                    'size_bytes': signature[0],
                    'mtime_ns': signature[1],
                    'ctime_ns': signature[2],
                }
            except Exception as exc:
                errors[raw_path] = f'{type(exc).__name__}: {exc}'
                if raw_path in self._cache:
                    del self._cache[raw_path]
                    changed = True

        if changed and self._cache_path is not None:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._cache_path.with_suffix(
                self._cache_path.suffix + '.tmp')
            with temporary.open('wb') as output:
                pickle.dump(
                    {
                        'version': METADATA_CACHE_VERSION,
                        'entries': self._cache,
                    },
                    output,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            temporary.replace(self._cache_path)
        return {'records': records, 'errors': errors}

    @staticmethod
    def _extract_metadata(state: Mapping[str, Any]) -> dict[str, Any]:
        config = state.get('config', {})
        policy = config.get('policy', {}) if isinstance(config, Mapping) else {}
        dataset = config.get('dataset', {}) if isinstance(config, Mapping) else {}
        raw_allowed = (
            dataset.get('allowed_characters')
            if isinstance(dataset, Mapping) else None
        )

        raw_names: Any = None
        rl_config = state.get('rl_config', {})
        if isinstance(rl_config, Mapping):
            agent = rl_config.get('agent', {})
            if isinstance(agent, Mapping):
                raw_names = agent.get('name')
        if raw_names is None:
            agent_config = state.get('agent_config', {})
            if isinstance(agent_config, Mapping):
                raw_names = agent_config.get('name')
        if isinstance(raw_names, str):
            agent_names = (raw_names,)
        elif raw_names is None:
            agent_names = ()
        else:
            agent_names = tuple(str(name) for name in raw_names)

        raw_name_map = state.get('name_map', {})
        name_map = (
            {str(name): int(code) for name, code in raw_name_map.items()}
            if isinstance(raw_name_map, Mapping) else {}
        )
        return {
            'backend': ('jax' if isinstance(state.get('state', {}).get('policy'), dict)
                        else 'tf'),
            'step': (
                int(state['step']) if state.get('step') is not None else None
            ),
            'policy_delay_frames': (
                int(policy['delay']) if isinstance(policy, Mapping)
                and 'delay' in policy else None
            ),
            'allowed_characters': (
                str(raw_allowed) if raw_allowed else None
            ),
            'agent_names': agent_names,
            'name_map': name_map,
        }


RemoteMetadataLoader = ray.remote(num_cpus=1, num_gpus=0)(_MetadataLoader)


def supported_playstyles(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    direct_names = metadata.get('agent_names')
    if direct_names:
        names = _deduplicate_names(direct_names)
        if names:
            return names
    name_map = metadata.get('name_map', {})
    if not isinstance(name_map, Mapping):
        return ()
    by_code: dict[int, str] = {}
    for name, code in name_map.items():
        by_code.setdefault(int(code), str(name))
    return tuple(by_code[code] for code in sorted(by_code))


def supported_characters(
    metadata: Mapping[str, Any],
) -> Optional[tuple[str, ...]]:
    raw = metadata.get('allowed_characters')
    if not raw:
        return None
    characters = data_lib.chars_from_string(raw)
    if characters is None:
        return None
    return tuple(character.name for character in characters)


def policy_delay(metadata: Mapping[str, Any]) -> int:
    try:
        return int(metadata['policy_delay_frames'])
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelCatalogError('Checkpoint has no valid config.policy.delay.') from exc


def descriptor_from_metadata(
    model_id: str,
    path: Path,
    metadata: Mapping[str, Any],
    checkpoint_size_bytes: int,
    checkpoint_mtime_ns: int,
    checkpoint_ctime_ns: int,
) -> ModelDescriptor:
    playstyles = supported_playstyles(metadata)
    default_playstyle = playstyles[0] if playstyles else nametags.DEFAULT_NAME
    return ModelDescriptor(
        model_id=model_id,
        display_name=model_id,
        path=str(path),
        checkpoint_step=(
            int(metadata['step']) if metadata.get('step') is not None else None
        ),
        policy_delay_frames=policy_delay(metadata),
        supported_characters=supported_characters(metadata),
        playstyles=playstyles,
        default_playstyle=default_playstyle,
        checkpoint_size_bytes=int(checkpoint_size_bytes),
        checkpoint_mtime_ns=int(checkpoint_mtime_ns),
        checkpoint_ctime_ns=int(checkpoint_ctime_ns),
        metadata=dict(metadata),
    )


class ModelCatalog:
    def __init__(
        self,
        settings: ModelSettings,
        cache_path: Optional[Path] = None,
    ):
        self.settings = settings
        self.version = 0
        self._models: dict[str, ModelDescriptor] = {}
        self._errors: dict[str, str] = {}
        self._cache_path = cache_path

    @property
    def models(self) -> Mapping[str, ModelDescriptor]:
        return self._models

    @property
    def errors(self) -> Mapping[str, str]:
        return self._errors

    @property
    def default(self) -> ModelDescriptor:
        return self.get(self.settings.default_model_id)

    def get(self, model_id: str) -> ModelDescriptor:
        try:
            return self._models[model_id]
        except KeyError as exc:
            valid = ', '.join(sorted(self._models))
            raise ModelCatalogError(
                f'Unknown model {model_id!r}; available models: {valid}.') from exc

    def scan(self) -> CatalogCandidate:
        directory = self.settings.directory
        if not directory.is_dir():
            raise ModelCatalogError(f'Model directory does not exist: {directory}')

        paths = tuple(
            path for path in sorted(
                directory.iterdir(), key=lambda value: value.name)
            if path.is_file()
        )
        loader = RemoteMetadataLoader.remote(
            str(self._cache_path) if self._cache_path is not None else None)
        try:
            loaded = ray.get(loader.load_many.remote(
                tuple(str(path) for path in paths)))
        finally:
            ray.kill(loader, no_restart=True)
        candidate: dict[str, ModelDescriptor] = {}
        errors: dict[str, str] = {
            Path(path).name: detail
            for path, detail in loaded['errors'].items()
        }
        for path in paths:
            model_id = path.name
            record = loaded['records'].get(str(path))
            if record is None:
                logging.error(
                    'Failed to load Discordbot model metadata: %s: %s',
                    path,
                    errors.get(model_id, 'no metadata returned'),
                )
                continue
            try:
                candidate[model_id] = descriptor_from_metadata(
                    model_id,
                    path,
                    record['metadata'],
                    record['size_bytes'],
                    record['mtime_ns'],
                    record['ctime_ns'],
                )
            except Exception as exc:
                errors[model_id] = str(exc)
                logging.exception('Failed to load Discordbot model metadata: %s', path)

        default_model_id = self.settings.default_model_id
        if default_model_id not in candidate:
            raise ModelCatalogError(
                f'Default Discordbot model {default_model_id!r} is unavailable: '
                f'{errors.get(default_model_id, "not found")}')

        self._validate_character_defaults(candidate)
        return CatalogCandidate(candidate, errors)

    def commit(self, candidate: CatalogCandidate) -> Mapping[str, ModelDescriptor]:
        self._models = dict(candidate.models)
        self._errors = dict(candidate.errors)
        self.version += 1
        return self._models

    def reload(self) -> Mapping[str, ModelDescriptor]:
        return self.commit(self.scan())

    def _validate_character_defaults(
        self,
        models: Mapping[str, ModelDescriptor],
    ) -> None:
        for model_id, defaults in self.settings.character_defaults.items():
            if model_id not in models:
                raise ModelCatalogError(
                    f'Character defaults reference unknown model {model_id!r}.')
            model = models[model_id]
            for character, playstyles in defaults.items():
                character = character.upper()
                if (
                    model.supported_characters is not None
                    and character not in model.supported_characters
                ):
                    raise ModelCatalogError(
                        f'{model_id} default references unsupported character '
                        f'{character}.')
                for playstyle in playstyles:
                    if canonical_playstyle(model, playstyle) is None:
                        raise ModelCatalogError(
                            f'{model_id} default {character}={playstyle!r} is not '
                            f'in supported playstyles {model.playstyles}.')


def normalize_playstyle_intent(value: Optional[str]) -> PlaystyleIntent:
    if value is None or not value.strip():
        return PlaystyleIntent.default()
    stripped = value.strip()
    normalized = stripped.lower()
    if (
        stripped == DEFAULT_PLAYSTYLE_SENTINEL
        or normalized in ('default', 'none')
        or (normalized.startswith('default (') and normalized.endswith(')'))
    ):
        return PlaystyleIntent.default()
    return PlaystyleIntent.explicit(stripped)


def canonical_playstyle(
    model: ModelDescriptor,
    name: str,
) -> Optional[str]:
    normalized = nametags.normalize_name(name).lower()
    for supported in model.playstyles:
        if nametags.normalize_name(supported).lower() == normalized:
            return supported
    return None


def resolve_playstyle(
    model: ModelDescriptor,
    character: str,
    intent: PlaystyleIntent,
    character_defaults: Mapping[str, Mapping[str, tuple[str, ...]]],
) -> str:
    if intent.kind == PlaystyleKind.EXPLICIT:
        resolved = canonical_playstyle(model, intent.name or '')
        if resolved is None:
            valid = ', '.join(model.playstyles) if model.playstyles else 'none'
            raise ModelCatalogError(
                f'Playstyle {intent.name!r} is not supported by {model.model_id}; '
                f'valid playstyles: {valid}.')
        return resolved

    configured = character_defaults.get(model.model_id, {}).get(character.upper())
    if configured:
        resolved = canonical_playstyle(model, configured[0])
        if resolved is None:
            raise ModelCatalogError(
                f'Configured default {configured!r} is invalid for '
                f'{model.model_id}/{character}.')
        return resolved
    return model.default_playstyle


def validate_character(model: ModelDescriptor, character: str) -> str:
    character = character.upper()
    if (
        model.supported_characters is not None
        and character not in model.supported_characters
    ):
        valid = ', '.join(model.supported_characters)
        raise ModelCatalogError(
            f'Character {character} is not supported by {model.model_id}; '
            f'valid characters: {valid}.')
    return character


def resolve_bot_specs(
    model: ModelDescriptor,
    specs: Iterable[BotSpec],
    character_defaults: Mapping[str, Mapping[str, tuple[str, ...]]],
) -> tuple[BotSpec, ...]:
    specs = tuple(specs)
    expected_slots = tuple(range(1, len(specs) + 1))
    actual_slots = tuple(spec.bot_slot for spec in specs)
    if not 1 <= len(specs) <= 3:
        raise ModelCatalogError('A session must contain one to three bots.')
    if actual_slots != expected_slots:
        raise ModelCatalogError(
            f'Bot slots must be contiguous starting at one: {actual_slots}.')
    resolved = []
    for spec in specs:
        if spec.team not in (0, 1, 2):
            raise ModelCatalogError(
                f'Bot {spec.bot_slot} has invalid team {spec.team}; '
                'expected red, blue, or green.')
        character = validate_character(model, spec.character)
        playstyle = resolve_playstyle(
            model, character, spec.playstyle, character_defaults)
        resolved.append(BotSpec(
            bot_slot=spec.bot_slot,
            character=character,
            team=spec.team,
            playstyle=spec.playstyle,
            resolved_playstyle=playstyle,
            account_path=spec.account_path,
            slippi_port=spec.slippi_port,
        ))
    return tuple(resolved)
