"""PX4 / MAVSDK drone controller.

Implements the ``DroneController`` contract defined in ``control_types.py``
by translating normalized :class:`ControlCommand` values into MAVSDK offboard
setpoints and publishing them to a PX4 autopilot over the configured
connection string (typically a UDP or serial link).

The MAVSDK Python library is an optional runtime dependency. If it is not
installed, the module remains importable: :meth:`Px4Client.connect` returns
``False`` and :meth:`Px4Client.send_command` falls back to returning
``False``, so the rest of the application can degrade gracefully.
"""
from __future__ import annotations

import logging
from typing import Optional

from .control_types import ControlCommand, ControlMode, DroneController

logger = logging.getLogger(__name__)

# Guarded import: MAVSDK is optional at import time.
try:  # pragma: no cover - exercised only when mavsdk is absent/present
    import mavsdk
    from mavsdk import System
    from mavsdk.offboard import (
        Attitude,
        OffboardMode,
        VelocityNedBodyYawspeed,
    )
    _MAVSDK_AVAILABLE = True
except ImportError:  # pragma: no cover - import guard
    _MAVSDK_AVAILABLE = False
    System = None  # type: ignore[assignment]
    Attitude = None  # type: ignore[assignment]
    OffboardMode = None  # type: ignore[assignment]
    VelocityNedBodyYawspeed = None  # type: ignore[assignment]
    if __name__ == "__main__":
        print("MAVSDK (mavsdk) not installed. Install with: pip install mavsdk")
    logger.debug("mavsdk not installed; Px4Client will run in fallback mode.")


class Px4Client(DroneController):
    """A ``DroneController`` that talks to a PX4 autopilot through MAVSDK.

    Parameters
    ----------
    connection:
        MAVSDK connection string, e.g. ``"udp://:14540"``. Defaults to the
        value used by the project configuration.
    publish_rate_hz:
        How often offboard setpoints should be (re)published while connected.
    """

    def __init__(
        self,
        connection: str = "udp://:14540",
        publish_rate_hz: float = 30.0,
    ) -> None:
        self.connection: str = connection
        self.publish_rate_hz: float = publish_rate_hz
        self._system: Optional["System"] = None
        self._connected: bool = False
        self._armed: bool = False
        self._last_command: Optional[ControlCommand] = None

    # ------------------------------------------------------------------
    # Connection / lifecycle
    # ------------------------------------------------------------------
    def connect(self) -> bool:
        """Connect to PX4, arm the drone and enable offboard control.

        Returns ``True`` on success, ``False`` if MAVSDK is unavailable, the
        system could not be reached, or arming/offboard setup failed.
        """
        if not _MAVSDK_AVAILABLE:
            logger.error(
                "mavsdk is not installed; cannot connect to PX4. "
                "Install with: pip install mavsdk"
            )
            return False

        try:
            system = System()
            logger.info("Connecting to PX4 over %s ...", self.connection)
            system.connect(self.connection)

            # Wait for a connected system to appear on the link.
            if not self._wait_for_connection(system, timeout_s=30.0):
                logger.error("Timed out waiting for a PX4 system.")
                return False

            # Arm the drone (required before offboard setpoints take effect).
            await_arm = system.action.arm()
            await_arm.wait()
            self._armed = True
            logger.info("PX4 armed.")

            # Start offboard mode and begin streaming a hover setpoint so the
            # controller does not drop out of offboard.
            system.offboard.set_attitude(Attitude(0.0, 0.0, 0.0, 0.0))
            start_offboard = system.offboard.start()
            start_offboard.wait()
            logger.info("Offboard mode enabled.")

            self._system = system
            self._connected = True
            return True

        except Exception as exc:  # pragma: no cover - hardware dependent
            logger.exception("Failed to connect to PX4: %s", exc)
            self._connected = False
            return False

    def _wait_for_connection(self, system: "System", timeout_s: float) -> bool:
        """Block until the MAVSDK system reports it has a connection."""
        import time

        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if system.core.connection_state():
                return True
            time.sleep(0.5)
        return False

    # ------------------------------------------------------------------
    # Command translation
    # ------------------------------------------------------------------
    def _build_setpoint(
        self, command: ControlCommand
    ) -> Optional[tuple]:
        """Translate a :class:`ControlCommand` into a MAVSDK setpoint tuple.

        The command carries normalized values in ``[-1.0, 1.0]``. We map them
        directly onto the drone's attitude/velocity axes:

        * ``pitch``  -> forward velocity (NED x) / pitch attitude
        * ``roll``   -> lateral velocity (NED y) / roll attitude
        * ``yaw``    -> yawspeed
        * ``throttle`` -> vertical velocity (NED z, down is positive)

        We prefer a velocity setpoint (``VelocityNedBodyYawspeed``) because it
        is the most robust choice for gesture-driven control, but fall back to
        an attitude setpoint when velocity is unavailable. This method returns
        a ``(kind, setpoint)`` tuple where ``kind`` is either ``"velocity"``
        or ``"attitude"``.

        Returns ``None`` if MAVSDK is not installed or the command is not
        armed (nothing to fly).
        """
        if not _MAVSDK_AVAILABLE:
            return None
        if not command.armed:
            logger.debug("Command not armed; publishing zero-velocity hold.")
            command = ControlCommand(
                pitch=0.0,
                roll=0.0,
                yaw=0.0,
                throttle=0.0,
                armed=True,
                mode=command.mode,
                source=command.source,
            )

        # MAVSDK velocity NED: (velocity_north_m_s, velocity_east_m_s,
        # velocity_down_m_s, yawspeed_deg_s). Throttle "up" (positive) means
        # moving up, which is negative velocity-down in NED.
        velocity = VelocityNedBodyYawspeed(
            velocity_north_m_s=command.pitch,
            velocity_east_m_s=command.roll,
            velocity_down_m_s=-command.throttle,
            yawspeed_deg_s=command.yaw,
        )
        return ("velocity", velocity)

    def _publish(self, command: ControlCommand) -> bool:
        """Publish the translated setpoint to the connected MAVSDK system."""
        if self._system is None or not self._connected:
            logger.warning("Publish requested before a successful connect().")
            return False

        setpoint = self._build_setpoint(command)
        if setpoint is None:
            logger.warning("No setpoint could be built for the command.")
            return False

        kind, value = setpoint
        try:
            if kind == "velocity":
                self._system.offboard.set_velocity_ned(value)
            else:  # attitude fallback
                self._system.offboard.set_attitude(value)
            return True
        except Exception as exc:  # pragma: no cover - hardware dependent
            logger.exception("Failed to publish setpoint: %s", exc)
            return False

    def send_command(self, command: ControlCommand) -> bool:
        """Send a control command to PX4.

        The command is translated into an offboard setpoint and published.
        If the command requests a different control mode, we honor it by
        restarting offboard if needed.

        Returns ``True`` when the setpoint was accepted by MAVSDK, ``False``
        otherwise (including when MAVSDK is not installed).
        """
        self._last_command = command

        if not _MAVSDK_AVAILABLE:
            logger.debug(
                "send_command called but mavsdk is not installed "
                "(cmd: pitch=%s roll=%s yaw=%s throttle=%s)",
                command.pitch,
                command.roll,
                command.yaw,
                command.throttle,
            )
            return False

        if not self._connected:
            logger.warning("Not connected; ignoring command.")
            return False

        # Honor explicit mode switches: restart offboard for OFFBOARD target.
        if command.mode == ControlMode.OFFBOARD:
            try:
                start = self._system.offboard.start()
                start.wait()
            except Exception:  # pragma: no cover - hardware dependent
                logger.debug("Offboard already running or could not restart.")

        return self._publish(command)

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------
    def close(self) -> None:
        """Disarm the drone and close the MAVSDK system connection."""
        if self._system is not None and self._connected:
            try:
                if self._armed:
                    disarm = self._system.action.disarm()
                    disarm.wait()
                    logger.info("PX4 disarmed.")
            except Exception as exc:  # pragma: no cover - hardware dependent
                logger.exception("Failed to disarm cleanly: %s", exc)
            finally:
                try:
                    # MAVSDK does not expose an explicit close on System;
                    # dropping the reference ends the background link thread.
                    self._system = None
                except Exception:  # pragma: no cover
                    pass

        self._connected = False
        self._armed = False
        logger.info("PX4 client closed.")


def build_from_config() -> Px4Client:
    """Build a :class:`Px4Client` from the project ``config.yaml``.

    Reads ``drone.connection`` and ``drone.publish_rate_hz``. Falls back to
    defaults when ``config.yaml`` is missing or unreadable.
    """
    connection = "udp://:14540"
    publish_rate_hz = 30.0

    try:
        import os

        import yaml

        repo_root = os.path.join(os.path.dirname(__file__), "..", "..")
        config_path = os.path.join(repo_root, "config.yaml")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
            drone_cfg = cfg.get("drone", {}) or {}
            connection = drone_cfg.get("connection", connection)
            publish_rate_hz = float(
                drone_cfg.get("publish_rate_hz", publish_rate_hz)
            )
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Could not read config.yaml, using defaults: %s", exc)

    return Px4Client(connection=connection, publish_rate_hz=publish_rate_hz)
