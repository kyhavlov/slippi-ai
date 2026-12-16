"""Discordbot composition root."""

from __future__ import annotations

import argparse
import logging
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
import os
from pathlib import Path
import queue
import sys

import ray

from slippi_ai import jax_cache
from slippi_ai.discordbot.config import load_config
from slippi_ai.discordbot.coordinator import ServiceCoordinator
from slippi_ai.discordbot.discord_ui.bot import DiscordServiceBot
from slippi_ai.discordbot.inference.router import InferenceRouter
from slippi_ai.discordbot.model_catalog import ModelCatalog
from slippi_ai.discordbot.operations import OperationsServer
from slippi_ai.discordbot.preflight import run_preflight
from slippi_ai.discordbot.ray_runtime import start_ray
from slippi_ai.discordbot.telemetry import Telemetry


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Slippi AI Discord doubles bot')
    parser.add_argument(
        '--config',
        default='slippi_ai/discordbot/service.toml',
        help='Path to the service TOML configuration.',
    )
    parser.add_argument(
        '--preflight-only',
        action='store_true',
        help='Validate deployment configuration without Discord login.',
    )
    return parser.parse_args(argv)


def _configure_logging(log_dir: Path) -> QueueListener:
    log_dir.mkdir(parents=True, exist_ok=True)
    formatter = logging.Formatter(
        '%(asctime)s %(levelname)s %(processName)s %(name)s: %(message)s')
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    service_file = RotatingFileHandler(
        log_dir / 'service.log', maxBytes=16 * 1024 * 1024, backupCount=2)
    service_file.setFormatter(formatter)
    log_queue: queue.Queue = queue.Queue()
    listener = QueueListener(
        log_queue, stream, service_file, respect_handler_level=True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)
    root.addHandler(QueueHandler(log_queue))
    listener.start()
    return listener


def run(argv=None) -> None:
    args = _parse_args(argv)
    config = load_config(args.config)
    jax_cache.configure()
    log_listener = _configure_logging(config.runtime.log_dir)
    os.environ.setdefault('OMP_NUM_THREADS', '1')

    telemetry = None
    inference = None
    ray_started = False
    try:
        start_ray(config.runtime.ray_temp_dir)
        ray_started = True
        catalog = ModelCatalog(
            config.models,
            config.runtime.runtime_dir / 'model-metadata-v1.pkl',
        )
        catalog.reload()
        report = run_preflight(config, catalog)
        logging.info('Discordbot configuration preflight passed: %s', report)
        if args.preflight_only:
            return

        inference = InferenceRouter(
            config.models,
            config.dolphin.online_delay_frames,
            maximum_batch_size=len(config.dolphin.account_paths),
        )
        default_model = catalog.default
        inference.ensure_model(
            default_model,
            config.runtime.launch_timeout_s,
        )
        report['model_hosts'] = inference.stats()
        logging.info(
            'Discordbot inference ready: default_model=%s; other models will '
            'load on first use.',
            default_model.model_id,
        )

        telemetry = Telemetry(
            config.runtime.runtime_dir,
            config.runtime.log_dir,
            config.runtime.incident_dir,
            config.stable_hash(),
        )
        coordinator = ServiceCoordinator(
            config, catalog, inference, telemetry)
        operations = OperationsServer(
            coordinator,
            config.runtime.runtime_dir / 'discordbot.sock',
            report,
            activity_host=config.runtime.activity_host,
            activity_port=config.runtime.activity_port,
        )
        bot = DiscordServiceBot(config, coordinator, operations)
        bot.run(config.token, log_handler=None)
    finally:
        if telemetry is not None:
            try:
                telemetry.close()
            except Exception:
                logging.exception('Failed to close Discordbot telemetry')
        if inference is not None:
            try:
                inference.close()
            except Exception:
                logging.exception('Failed to close Discordbot inference hosts')
        if ray_started:
            try:
                ray.shutdown()
            except Exception:
                logging.exception('Failed to shut down Discordbot Ray runtime')
        try:
            log_listener.stop()
        except Exception:
            logging.exception('Failed to stop Discordbot log listener')


if __name__ == '__main__':
    run()
