"""Scenario families. Importing this package registers them with :class:`avsim.world.Scenario`."""
from .drive_course import DriveCourse  # noqa: F401
from .fusion_night import FusionNight  # noqa: F401
from .parking_aa import ParkingAA  # noqa: F401
from .custom import CustomScenario  # noqa: F401

__all__ = ["FusionNight", "DriveCourse", "ParkingAA", "CustomScenario"]
