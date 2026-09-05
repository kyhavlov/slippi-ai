from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from slippi_ai.discordbot.domain import (
    BotSpec,
    CapacitySnapshot,
    DelayPlan,
    MatchPhase,
    PlaystyleIntent,
    ServiceSnapshot,
    SessionPhase,
    SessionSnapshot,
    UserRef,
    WorkerSnapshot,
)
from slippi_ai.discordbot.telemetry import Telemetry


class TelemetryTest(unittest.TestCase):
    def test_close_flushes_queued_events_and_latest_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            telemetry = Telemetry(
                root / 'runtime',
                root / 'logs',
                root / 'incidents',
                'test',
            )
            snapshot = ServiceSnapshot(
                started_at_utc='now',
                uptime_seconds=1,
                catalog_version=2,
                default_model_id='model',
                capacity=CapacitySnapshot(2, 0, 0),
                sessions=(),
                recent_sessions=(),
            )
            telemetry.emit('first', value=1)
            telemetry.write_snapshot(snapshot)
            telemetry.emit('second', value=2)
            telemetry.close()

            events = [
                json.loads(line)
                for line in telemetry.journal_path.read_text().splitlines()
            ]
            self.assertEqual(
                [event['event_type'] for event in events],
                ['first', 'second'],
            )
            written_snapshot = json.loads(telemetry.snapshot_path.read_text())
            self.assertEqual(written_snapshot['catalog_version'], 2)

    def test_incident_captures_dolphin_log_tail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dolphin_log = root / 'dolphin.log'
            dolphin_log.write_bytes(b'x' * (300 * 1024) + b'important failure\n')
            runtime_log = root / 'session.log'
            runtime_log.write_bytes(b'y' * (600 * 1024) + b'runtime failure\n')
            telemetry = Telemetry(
                root / 'runtime',
                root / 'logs',
                root / 'incidents',
                'test',
            )
            session = SessionSnapshot(
                session_id='failed-session',
                interaction_id=1,
                owner=UserRef(10, 'Readable Name'),
                connect_code='TEST123',
                phase=SessionPhase.FAILED,
                match_phase=MatchPhase.GAMEPLAY,
                created_at_utc='now',
                age_seconds=1,
                model_id='model',
                pending_model_id=None,
                bot_specs=(BotSpec(
                    1, 'FOX', 0, PlaystyleIntent.default(), 'Cody'),),
                delay_plan=DelayPlan.build(21, 15),
                runtime_log_path=str(runtime_log),
                workers=(WorkerSnapshot(
                    1, True, False, dolphin_log_path=str(dolphin_log)),
                    WorkerSnapshot(2, False, False,
                                   dolphin_log_path=str(root / 'missing.log'))),
            )
            service = ServiceSnapshot(
                started_at_utc='now',
                uptime_seconds=1,
                catalog_version=1,
                default_model_id='model',
                capacity=CapacitySnapshot(1, 1, 1, 1),
                sessions=(session,),
                recent_sessions=(),
            )

            incident = telemetry.capture(session, service)
            telemetry.close()

            copied = incident / 'dolphin-bot-1.log'
            self.assertEqual(copied.read_bytes(), dolphin_log.read_bytes()[-256 * 1024:])
            self.assertEqual((incident / 'session-runtime.log').read_bytes(),
                             runtime_log.read_bytes()[-512 * 1024:])
            manifest = json.loads((incident / 'incident.json').read_text())
            self.assertTrue(manifest['dolphin_logs'][0]['captured'])
            self.assertEqual(manifest['runtime_log']['captured_bytes'], 512 * 1024)
            self.assertFalse(manifest['dolphin_logs'][1]['captured'])
            self.assertIn('error', manifest['dolphin_logs'][1])


if __name__ == '__main__':
    unittest.main()
