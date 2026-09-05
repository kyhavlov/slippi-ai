"""Discord doubles bot service.

The package keeps Discord, session coordination, Dolphin I/O, and TensorFlow
inference behind explicit boundaries.  Use ``python -m slippi_ai.discordbot``
to start the service.
"""

from slippi_ai.discordbot.domain import (
    BotSpec,
    LaunchRequest,
    ModelDescriptor,
    SessionPhase,
    SessionSnapshot,
)

__all__ = [
    'BotSpec',
    'LaunchRequest',
    'ModelDescriptor',
    'SessionPhase',
    'SessionSnapshot',
]
