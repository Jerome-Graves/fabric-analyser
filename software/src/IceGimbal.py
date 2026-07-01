"""Serial client for the ICEGIMBAL motion firmware.

This is the single boundary between the Python stack and the instrument
hardware. It wraps the firmware's line-based ASCII protocol (documented at the
top of ``firmware/Fabric_Analyser_2_Firmware.ino``) in typed methods and
dataclasses, so the rest of the software never touches the serial port or
parses raw replies.

Protocol in brief: one command per line; the device answers ``OK ...`` on
success or ``ERR <reason>`` on failure. Every reply this client parses has a
matching regular expression in the ``IceGimbal`` class; those patterns mirror
the firmware's print statements exactly, so if you change one you must change
the other.

Typical use::

    with IceGimbal(auto_connect=True) as g:
        g.handshake()
        g.set_light(15)
        g.move(pitch_deg=0, roll_deg=0, yaw_deg=45)

To target different motion hardware, reimplement this class against the same
method signatures; nothing else in the stack needs to change.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import serial
from serial.tools import list_ports


# --- Reply containers --------------------------------------------------------
# Each dataclass mirrors one firmware reply. ``raw`` keeps the original line for
# logging/debugging. Angles are degrees; "abs" fields are raw encoder readings,
# the plain pitch/roll/yaw fields are relative to the calibrated zero.


@dataclass
class GimbalStatus:
    pitch_deg: float
    roll_deg: float
    yaw_deg: float
    light_percent: float
    raw: str


@dataclass
class GimbalRawStatus:
    pitch_deg: float
    roll_deg: float
    yaw_deg: float
    yaw_wrapped_deg: float
    light_percent: float
    pitch_abs_deg: float
    roll_abs_deg: float
    yaw_steps_per_rev: float
    step_period_pitch_us: float
    step_period_roll_us: float
    step_period_yaw_us: float
    raw: str


@dataclass
class MotionConfig:
    pitch_fast_period_us: float
    pitch_creep_period_us: float
    pitch_approach_window_deg: float
    roll_fast_period_us: float
    roll_creep_period_us: float
    roll_approach_window_deg: float
    yaw_period_us: float
    yaw_direction_sign: int
    yaw_steps_per_rev: Optional[float]
    raw: str


@dataclass
class FileSystemInfo:
    ready: bool
    formatted_on_boot: bool
    file_exists: bool
    raw: str


@dataclass
class TraceSample:
    t_ms: int
    measured_deg: float
    error_deg: float
    step_period_us: float


@dataclass
class TraceResult:
    axis: str
    target_deg: float
    final_deg: float
    samples: List[TraceSample]
    raw_lines: List[str]


@dataclass
class MoveResult:
    pitch_deg: float
    roll_deg: float
    yaw_deg: float
    raw: str


class IceGimbalError(Exception):
    pass


class IceGimbalConnectionError(IceGimbalError):
    pass


class IceGimbalProtocolError(IceGimbalError):
    pass


class IceGimbal:
    """Typed client for the ICEGIMBAL gimbal controller over USB serial.

    Method groups:
      * connection: ``connect``, ``connect_auto``, ``close``, ``list_ports``
      * handshake/query: ``hello``, ``ping``, ``get_id``, ``get_status``,
        ``get_status_raw``, ``get_motion_config``, ``get_filesystem_info``
      * motion: ``move``, ``home``, ``zero_yaw``, ``set_light``, ``trace_axis_move``
      * calibration: ``set_calibration_value``, ``set_step_period_us``,
        ``set_creep_period_us``, ``set_approach_window_deg``, ``save``, ``get_settings``

    The class regexes below parse each firmware reply; they are the Python side
    of the protocol contract and must stay in step with the firmware.
    """

    # Compiled patterns for each firmware reply (see module docstring).
    STATUS_RE = re.compile(r"^OK STATUS P\s+([-+]?\d*\.?\d+)\s+R\s+([-+]?\d*\.?\d+)\s+Y\s+([-+]?\d*\.?\d+)\s+L\s+([-+]?\d*\.?\d+)\s*$")
    MOVE_RE = re.compile(r"^OK M P\s+([-+]?\d*\.?\d+)\s+R\s+([-+]?\d*\.?\d+)\s+Y\s+([-+]?\d*\.?\d+)\s*$")
    AXIS_RE = re.compile(r"^OK\s+([PRY])\s+([-+]?\d*\.?\d+)\s*$")
    LIGHT_RE = re.compile(r"^OK L\s+([-+]?\d*\.?\d+)\s*$")
    STATUSRAW_RE = re.compile(r"^OK STATUSRAW P\s+([-+]?\d*\.?\d+)\s+R\s+([-+]?\d*\.?\d+)\s+Y\s+([-+]?\d*\.?\d+)\s+YW\s+([-+]?\d*\.?\d+)\s+L\s+([-+]?\d*\.?\d+)\s+PA\s+([-+]?\d*\.?\d+)\s+RA\s+([-+]?\d*\.?\d+)\s+YSPR\s+([-+]?\d*\.?\d+)\s+SP\s+([-+]?\d*\.?\d+)\s+SR\s+([-+]?\d*\.?\d+)\s+SY\s+([-+]?\d*\.?\d+)\s*$")
    MOTIONCFG_RE = re.compile(r"^OK MOTIONCFG PP\s+(\d+)\s+PC\s+(\d+)\s+PA\s+([-+]?\d*\.?\d+)\s+RP\s+(\d+)\s+RC\s+(\d+)\s+RA\s+([-+]?\d*\.?\d+)\s+YP\s+(\d+)(?:\s+YDIR\s+([-+]?\d+))?(?:\s+YSPR\s+([-+]?\d*\.?\d+))?\s*$")
    FSINFO_RE = re.compile(r"^OK FS READY\s+(\d+)\s+FORMATTED\s+(\d+)\s+FILE\s+(\d+)\s*$")
    TRACE_BEGIN_RE = re.compile(r"^OK TRACE_BEGIN\s+([PR])\s+TARGET\s+([-+]?\d*\.?\d+)\s*$")
    TRACE_LINE_RE = re.compile(r"^TRACE\s+(\d+)\s+([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+(\d+)\s*$")
    TRACE_END_RE = re.compile(r"^OK TRACE_END\s+([PR])\s+FINAL\s+([-+]?\d*\.?\d+)\s*$")

    def __init__(
        self,
        port: Optional[str] = None,
        baud_rate: int = 115200,
        timeout: float = 1.0,
        move_timeout: float = 20.0,
        auto_connect: bool = False,
        reset_delay_s: float = 2.0,
    ) -> None:
        self.port = port
        self.baud_rate = baud_rate
        self.timeout = timeout
        self.move_timeout = move_timeout
        self.reset_delay_s = reset_delay_s
        self.ser: Optional[serial.Serial] = None

        if auto_connect:
            self.connect_auto()
        elif port is not None:
            self.connect(port)

    def __enter__(self) -> "IceGimbal":
        if self.ser is None:
            if self.port is None:
                raise IceGimbalConnectionError("No port specified and auto_connect not enabled.")
            self.connect(self.port)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @staticmethod
    def list_ports() -> List[Tuple[str, str]]:
        return [(p.device, p.description) for p in list_ports.comports()]

    @staticmethod
    def _score_port(description: str) -> int:
        """Heuristic rank for auto-detect: prefer USB-serial adapters, avoid Bluetooth."""
        d = (description or "").lower()
        score = 0
        if "usb serial" in d:
            score += 100
        if "arduino" in d:
            score += 90
        if "ch340" in d or "cp210" in d or "ftdi" in d:
            score += 80
        if "usb" in d:
            score += 50
        if "bluetooth" in d:
            score -= 100
        return score

    def connect(self, port: str) -> None:
        try:
            self.ser = serial.Serial(
                port=port,
                baudrate=self.baud_rate,
                timeout=self.timeout,
                write_timeout=self.timeout,
            )
            try:
                self.ser.set_buffer_size(rx_size=4096, tx_size=4096)
            except Exception:
                pass
            self.port = port
            time.sleep(self.reset_delay_s)
            self._flush_startup()
        except serial.SerialException as e:
            ports = self.list_ports()
            msg = [f"Could not open serial port {port!r}."]
            if ports:
                msg.append("Available ports:")
                for dev, desc in ports:
                    msg.append(f"  {dev} - {desc}")
            raise IceGimbalConnectionError("\n".join(msg)) from e

    def close(self) -> None:
        if self.ser is not None:
            try:
                self.ser.close()
            finally:
                self.ser = None

    def _require_connection(self) -> serial.Serial:
        if self.ser is None or not self.ser.is_open:
            raise IceGimbalConnectionError("Serial port is not connected.")
        return self.ser

    def _flush_startup(self) -> None:
        ser = self._require_connection()
        time.sleep(0.2)
        ser.reset_input_buffer()
        ser.reset_output_buffer()

    def _send(self, command: str, response_timeout: Optional[float] = None) -> str:
        """Write one command line and return the single reply line.

        Raises ``IceGimbalProtocolError`` on no response or an ``ERR`` reply.
        Use ``response_timeout`` for commands that block (e.g. moves).
        """
        ser = self._require_connection()
        old_timeout = ser.timeout
        try:
            ser.timeout = self.timeout if response_timeout is None else response_timeout
            ser.reset_input_buffer()
            ser.write((command.strip() + "\n").encode("utf-8"))
            ser.flush()
            line = ser.readline().decode("utf-8", errors="replace").strip()
            if not line:
                raise IceGimbalProtocolError(f"No response for command: {command}")
            if line.startswith("ERR"):
                raise IceGimbalProtocolError(f"Device returned error: {line}")
            return line
        finally:
            ser.timeout = old_timeout

    def connect_auto(self) -> None:
        """Try each serial port (best candidates first) and keep the one that
        answers HELLO as an ICEGIMBAL device. Raises if none match."""
        ports = list(list_ports.comports())
        if not ports:
            raise IceGimbalConnectionError("No serial ports detected.")

        ports_sorted = sorted(ports, key=lambda p: self._score_port(p.description), reverse=True)
        errors = []
        for p in ports_sorted:
            desc = p.description or ""
            try:
                print(f"Trying {p.device} - {desc}")
                self.connect(p.device)
                resp = self.hello("autodetect")
                if "ICEGIMBAL" in resp.upper():
                    print(f"Connected to IceGimbal on {p.device}")
                    return
                errors.append(f"{p.device}: unexpected HELLO response: {resp}")
                self.close()
            except Exception as e:
                errors.append(f"{p.device}: {e}")
                self.close()

        msg = ["Could not auto-detect the IceGimbal device.", "Tried ports:"]
        msg.extend(f"  {e}" for e in errors)
        raise IceGimbalConnectionError("\n".join(msg))

    def hello(self, token: str = "python") -> str:
        return self._send(f"HELLO {token}")

    def ping(self) -> str:
        line = self._send("PING")
        if line != "PONG":
            raise IceGimbalProtocolError(f"Unexpected PING response: {line}")
        return line

    def get_id(self) -> str:
        return self._send("ID")

    def zero_yaw(self) -> float:
        line = self._send("YZERO", response_timeout=self.move_timeout)
        m = self.AXIS_RE.match(line)
        if not m or m.group(1) != "Y":
            raise IceGimbalProtocolError(f"Unexpected YZERO response: {line}")
        return float(m.group(2))

    def home(self) -> MoveResult:
        return self._parse_move(self._send("HOME", response_timeout=self.move_timeout))

    def get_status(self) -> GimbalStatus:
        line = self._send("STATUS")
        m = self.STATUS_RE.match(line)
        if not m:
            raise IceGimbalProtocolError(f"Unexpected STATUS response: {line}")
        return GimbalStatus(
            pitch_deg=float(m.group(1)),
            roll_deg=float(m.group(2)),
            yaw_deg=float(m.group(3)),
            light_percent=float(m.group(4)),
            raw=line,
        )

    def _parse_move(self, line: str) -> MoveResult:
        m = self.MOVE_RE.match(line)
        if not m:
            raise IceGimbalProtocolError(f"Unexpected MOVE response: {line}")
        return MoveResult(
            pitch_deg=float(m.group(1)),
            roll_deg=float(m.group(2)),
            yaw_deg=float(m.group(3)),
            raw=line,
        )

    def move(self, pitch_deg: float, roll_deg: float, yaw_deg: float) -> MoveResult:
        return self._parse_move(self._send(f"M {pitch_deg:.2f} {roll_deg:.2f} {yaw_deg:.2f}", response_timeout=self.move_timeout))

    def set_light(self, percent: float) -> float:
        if not (0.0 <= percent <= 100.0):
            raise ValueError("Light percent must be between 0 and 100.")
        line = self._send(f"L {percent:.2f}")
        m = self.LIGHT_RE.match(line)
        if not m:
            raise IceGimbalProtocolError(f"Unexpected light response: {line}")
        return float(m.group(1))

    def lights_off(self) -> float:
        return self.set_light(0.0)

    def handshake(self, token: str = "python") -> dict:
        return {
            "hello": self.hello(token),
            "ping": self.ping(),
            "id": self.get_id(),
            "status": self.get_status(),
        }

    def get_status_raw(self) -> GimbalRawStatus:
        line = self._send("STATUSRAW")
        m = self.STATUSRAW_RE.match(line)
        if not m:
            raise IceGimbalProtocolError(f"Unexpected STATUSRAW response: {line}")
        return GimbalRawStatus(
            pitch_deg=float(m.group(1)),
            roll_deg=float(m.group(2)),
            yaw_deg=float(m.group(3)),
            yaw_wrapped_deg=float(m.group(4)),
            light_percent=float(m.group(5)),
            pitch_abs_deg=float(m.group(6)),
            roll_abs_deg=float(m.group(7)),
            yaw_steps_per_rev=float(m.group(8)),
            step_period_pitch_us=float(m.group(9)),
            step_period_roll_us=float(m.group(10)),
            step_period_yaw_us=float(m.group(11)),
            raw=line,
        )

    def get_motion_config(self) -> MotionConfig:
        line = self._send("MOTIONCFG")
        m = self.MOTIONCFG_RE.match(line)
        if not m:
            raise IceGimbalProtocolError(f"Unexpected MOTIONCFG response: {line}")
        ydir = int(m.group(8)) if m.group(8) is not None else 1
        yspr = float(m.group(9)) if m.group(9) is not None else None
        return MotionConfig(
            pitch_fast_period_us=float(m.group(1)),
            pitch_creep_period_us=float(m.group(2)),
            pitch_approach_window_deg=float(m.group(3)),
            roll_fast_period_us=float(m.group(4)),
            roll_creep_period_us=float(m.group(5)),
            roll_approach_window_deg=float(m.group(6)),
            yaw_period_us=float(m.group(7)),
            yaw_direction_sign=(-1 if ydir < 0 else 1),
            yaw_steps_per_rev=yspr,
            raw=line,
        )

    def get_filesystem_info(self) -> FileSystemInfo:
        line = self._send("FSINFO")
        m = self.FSINFO_RE.match(line)
        if not m:
            raise IceGimbalProtocolError(f"Unexpected FSINFO response: {line}")
        return FileSystemInfo(
            ready=bool(int(m.group(1))),
            formatted_on_boot=bool(int(m.group(2))),
            file_exists=bool(int(m.group(3))),
            raw=line,
        )

    def save(self) -> str:
        return self._send("SAVE")

    def set_calibration_value(self, key: str, value: float) -> str:
        key = str(key).strip().upper()
        return self._send(f"CAL {key} {float(value):.6f}")

    def set_step_period_us(self, axis: str, period_us: float) -> str:
        axis = str(axis).strip().upper()
        if axis not in {"P", "R", "Y"}:
            raise ValueError("axis must be P, R, or Y")
        return self._send(f"SPD {axis} {float(period_us):.3f}")

    def set_creep_period_us(self, axis: str, period_us: float) -> str:
        axis = str(axis).strip().upper()
        if axis not in {"P", "R"}:
            raise ValueError("axis must be P or R")
        return self._send(f"CRP {axis} {float(period_us):.3f}")

    def set_approach_window_deg(self, axis: str, deg: float) -> str:
        axis = str(axis).strip().upper()
        if axis not in {"P", "R"}:
            raise ValueError("axis must be P or R")
        return self._send(f"APW {axis} {float(deg):.3f}")

    def trace_axis_move(self, axis: str, target_deg: float, timeout: Optional[float] = None) -> TraceResult:
        """Move one tilt axis (P or R) while collecting the firmware's streamed
        TRACE samples (time, measured angle, error, step period).

        Unlike ``move``, this reads many lines between the TRACE_BEGIN and
        TRACE_END markers, so it does its own serial loop instead of ``_send``.
        Used by ``calibrate_machine.py`` to tune the motion profile.
        """
        axis = str(axis).strip().upper()
        if axis not in {"P", "R"}:
            raise ValueError("axis must be P or R")

        ser = self._require_connection()
        old_timeout = ser.timeout
        deadline = time.time() + (timeout if timeout is not None else self.move_timeout)
        raw_lines: List[str] = []
        samples: List[TraceSample] = []
        begin_axis: Optional[str] = None
        begin_target: Optional[float] = None

        try:
            ser.timeout = 0.25
            ser.reset_input_buffer()
            ser.write((f"TRACE {axis} {float(target_deg):.3f}\n").encode("utf-8"))
            ser.flush()

            while True:
                if time.time() > deadline:
                    raise IceGimbalProtocolError(f"TRACE {axis} timed out")
                line = ser.readline().decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                raw_lines.append(line)
                if line.startswith("ERR"):
                    raise IceGimbalProtocolError(f"Device returned error during TRACE: {line}")

                m = self.TRACE_BEGIN_RE.match(line)
                if m:
                    begin_axis = m.group(1)
                    begin_target = float(m.group(2))
                    continue

                m = self.TRACE_LINE_RE.match(line)
                if m:
                    samples.append(
                        TraceSample(
                            t_ms=int(m.group(1)),
                            measured_deg=float(m.group(2)),
                            error_deg=float(m.group(3)),
                            step_period_us=float(m.group(4)),
                        )
                    )
                    continue

                m = self.TRACE_END_RE.match(line)
                if m:
                    end_axis = m.group(1)
                    final_deg = float(m.group(2))
                    if begin_axis is None or begin_target is None:
                        raise IceGimbalProtocolError(f"TRACE ended without valid begin line: {line}")
                    if end_axis != begin_axis:
                        raise IceGimbalProtocolError(f"TRACE axis mismatch: {begin_axis} vs {end_axis}")
                    return TraceResult(
                        axis=end_axis,
                        target_deg=float(begin_target),
                        final_deg=final_deg,
                        samples=samples,
                        raw_lines=raw_lines,
                    )
        finally:
            ser.timeout = old_timeout

    def get_settings(self) -> Dict[str, Any]:
        """Collect all persisted calibration/motion values into one dict.

        Encoder zeros are recovered as (absolute reading - relative angle), the
        inverse of how the firmware applies them.
        """
        s = self.get_status_raw()
        motion = self.get_motion_config()
        return {
            "pitch_zero_abs_deg": s.pitch_abs_deg - s.pitch_deg,
            "roll_zero_abs_deg": s.roll_abs_deg - s.roll_deg,
            "yaw_steps_per_rev": s.yaw_steps_per_rev,
            "yaw_direction_sign": motion.yaw_direction_sign,
            "step_period_pitch_us": s.step_period_pitch_us,
            "step_period_roll_us": s.step_period_roll_us,
            "step_period_yaw_us": s.step_period_yaw_us,
            "pitch_creep_period_us": motion.pitch_creep_period_us,
            "roll_creep_period_us": motion.roll_creep_period_us,
            "pitch_approach_window_deg": motion.pitch_approach_window_deg,
            "roll_approach_window_deg": motion.roll_approach_window_deg,
        }
