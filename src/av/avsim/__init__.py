"""avsim: a small, deterministic autonomous-driving simulator (NumPy only).

Typical use::

    from avsim import Scenario, run_tracker, replay_actions, metrics
    env = Scenario.make("fusion_night", seed=123)
    meas = env.measurements()

See ``docs/python-api.md`` for the frozen interface. ``avsim.reference`` (solutions) is deliberately
not imported here.
"""
from . import metrics  # noqa: F401
from .log import read_log, validate_log, write_log  # noqa: F401
from .replay import load_estimates, replay_actions, run_episode, save_estimates  # noqa: F401
from .runner import run_tracker  # noqa: F401
from .seeds import session_tag, student_seed  # noqa: F401
from .world import Scenario  # noqa: F401

__version__ = "0.1.0"
