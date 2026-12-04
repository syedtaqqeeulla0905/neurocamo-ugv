"""
Jetson Xavier NX GPS (u-blox NEO-6M on /dev/ttyTHS0) + ESP32 Ra-02 LoRa Bridge
==============================================================================
Matches the NeuroCamo hardware circuit:
  - U3 (u-blox NEO-6M GPS) -> Jetson Xavier NX J10 Pin 8 (TX) / Pin 10 (RX) = /dev/ttyTHS0 @ 9600 baud
  - U2 (ESP32 DevKit V1 + U5 Ra-02 SX1278 433 MHz LoRa) -> Jetson USB Port 2 = /dev/ttyUSB0 @ 115200 baud

Works with `pyserial` when installed, and includes a Linux termios fallback so
Jetson /dev/ttyTHS0 GPS reading works even without installing extra packages.
"""

from __future__ import annotations

import glob
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime

try:
    import serial  # type: ignore
except ImportError:
    serial = None


def _nmea_to_decimal(coord: str, hemi: str) -> float | None:
    if not coord or not hemi:
        return None
    try:
        dot = coord.index(".")
        deg_len = dot - 2
        if deg_len <= 0:
            return None
        deg = float(coord[:deg_len])
        minutes = float(coord[deg_len:])
        val = deg + (minutes / 60.0)
        if hemi.upper() in ("S", "W"):
            val = -val
        return round(val, 6)
    except Exception:
        return None


def _open_linux_serial_raw(port: str, baud: int):
    """Minimal Linux termios reader/writer fallback when pyserial is unavailable."""
    import termios

    fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attrs = termios.tcgetattr(fd)
    baud_map = {
        9600: termios.B9600,
        19200: termios.B19200,
        38400: termios.B38400,
        57600: termios.B57600,
        115200: termios.B115200,
    }
    b_const = baud_map.get(baud, termios.B9600)
    attrs[0] = 0  # iflag
    attrs[1] = 0  # oflag
    attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
    attrs[3] = 0  # lflag (raw)
    attrs[4] = b_const
    attrs[5] = b_const
    termios.tcsetattr(fd, termios.TCSANOW, attrs)
    return fd


class GPSLoRaManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop = threading.Event()

        self.gps_port_env = os.environ.get("NEUROCAMO_GPS_PORT", "").strip()
        self.gps_baud = int(os.environ.get("NEUROCAMO_GPS_BAUD", "9600"))
        self.lora_port_env = os.environ.get("NEUROCAMO_LORA_PORT", "").strip()
        self.lora_baud = int(os.environ.get("NEUROCAMO_LORA_BAUD", "115200"))

        self._gps: dict = {
            "connected": False,
            "port": None,
            "fix": False,
            "lat": None,
            "lon": None,
            "alt_m": None,
            "sats": 0,
            "speed_kmh": 0.0,
            "hdop": None,
            "last_nmea_at": None,
            "status_text": "SEARCHING UART (/dev/ttyTHS0)",
            "is_simulated": False,
            "is_replay": False,
            "replay_file": None,
        }

        self._lora: dict = {
            "connected": False,
            "port": None,
            "frequency_mhz": 433.0,
            "module": "Ai-Thinker Ra-02 (SX1278)",
            "tx_count": 0,
            "queued_count": 0,
            "sent_count": 0,
            "last_tx_at": None,
            "last_packet": None,
            "last_ack": None,
            "rssi_dbm": None,
            "status_text": "SEARCHING ESP32 USB (/dev/ttyUSB0)",
        }

        self._tx_log: deque[dict] = deque(maxlen=25)
        self._target_pins: deque[dict] = deque(maxlen=40)
        self._lora_ser = None
        self._lora_fd: int | None = None
        self._last_lora_tx_mono: float = 0.0
        self._last_lora_stat: str = ""
        self._last_lora_pkt: str = ""
        self._autotrack_cmd: str = "s"
        self._last_autotrack_step_mono: float = 0.0
        self._replay_stop = threading.Event()
        self._replay_thread: threading.Thread | None = None
        self._rover: dict = {
            "autotrack": False,
            "motor_connected": False,
            "last_cmd": "s",
            "last_cmd_label": "STOP",
            "last_cmd_at": None,
            "source": "standby",
            "speed": 255,
            "deadzone_deg": 8.0,
            "sent_hw": False,
        }

        self._gps_thread = threading.Thread(target=self._gps_loop, daemon=True, name="gps-uart-reader")
        self._lora_thread = threading.Thread(target=self._lora_loop, daemon=True, name="lora-esp32-bridge")
        self._autotrack_thread = threading.Thread(target=self._autotrack_heartbeat_loop, daemon=True, name="autotrack-hb")
        self._gps_thread.start()
        self._lora_thread.start()
        self._autotrack_thread.start()

    # ── GPS UART Reader (/dev/ttyTHS0 on Jetson Xavier NX) ───────────────────
    def _candidate_gps_ports(self) -> list[str]:
        if self.gps_port_env:
            return [self.gps_port_env]
        if sys.platform.startswith("linux"):
            cands = ["/dev/ttyTHS0", "/dev/ttyTHS1", "/dev/ttyAMA0"]
            return [p for p in cands if os.path.exists(p)]
        return []

    @staticmethod
    def _nmea_utc_seconds(line: str) -> float | None:
        parts = line.strip().split(",")
        if len(parts) < 2:
            return None
        tag = parts[0].upper()
        if tag not in ("$GPGGA", "$GNGGA", "$GPRMC", "$GNRMC"):
            return None
        t = parts[1].strip()
        if len(t) < 6:
            return None
        try:
            hh = int(t[0:2])
            mm = int(t[2:4])
            ss = float(t[4:])
            return hh * 3600.0 + mm * 60.0 + ss
        except Exception:
            return None

    def _parse_nmea_line(self, line: str, from_replay: bool = False) -> None:
        line = line.strip()
        if not line.startswith("$"):
            return
        with self._lock:
            if not from_replay and (self._gps.get("is_replay") or self._gps.get("is_simulated")):
                return
        if "*" in line:
            line = line.split("*", 1)[0]
        parts = line.split(",")
        tag = parts[0].upper()
        now_str = datetime.now().strftime("%H:%M:%S")

        if tag in ("$GPGGA", "$GNGGA") and len(parts) >= 10:
            fix_q = int(parts[6]) if parts[6].isdigit() else 0
            sats = int(parts[7]) if parts[7].isdigit() else 0
            hdop = float(parts[8]) if parts[8] else None
            alt = float(parts[9]) if parts[9] else None
            lat = _nmea_to_decimal(parts[2], parts[3]) if fix_q > 0 else None
            lon = _nmea_to_decimal(parts[4], parts[5]) if fix_q > 0 else None
            with self._lock:
                self._gps["last_nmea_at"] = now_str
                self._gps["sats"] = sats
                self._gps["hdop"] = hdop
                if fix_q > 0 and lat is not None and lon is not None:
                    self._gps["fix"] = True
                    self._gps["lat"] = lat
                    self._gps["lon"] = lon
                    self._gps["alt_m"] = round(alt, 1) if alt is not None else self._gps["alt_m"]
                    self._gps["is_simulated"] = False
                    if from_replay:
                        self._gps["is_replay"] = True
                        self._gps["status_text"] = f"REPLAY OF RECORDED GPS LOG ({sats} SATS)"
                    else:
                        self._gps["status_text"] = f"3D FIX LOCKED ({sats} SATS)"
                else:
                    if not self._gps["is_simulated"] and not from_replay:
                        self._gps["fix"] = False
                        self._gps["status_text"] = f"ACQUIRING SATELLITES ({sats} SATS)"
                    elif from_replay:
                        self._gps["is_replay"] = True
                        self._gps["status_text"] = f"REPLAY OF RECORDED GPS LOG ({sats} SATS)"

        elif tag in ("$GPRMC", "$GNRMC") and len(parts) >= 8:
            valid = parts[2].upper() == "A"
            lat = _nmea_to_decimal(parts[3], parts[4]) if valid else None
            lon = _nmea_to_decimal(parts[5], parts[6]) if valid else None
            knots = float(parts[7]) if parts[7] else 0.0
            with self._lock:
                self._gps["last_nmea_at"] = now_str
                if valid and lat is not None and lon is not None:
                    self._gps["fix"] = True
                    self._gps["lat"] = lat
                    self._gps["lon"] = lon
                    self._gps["speed_kmh"] = round(knots * 1.852, 1)
                    self._gps["is_simulated"] = False
                    if from_replay:
                        self._gps["is_replay"] = True
                        self._gps["status_text"] = f"REPLAY OF RECORDED GPS LOG ({self._gps['sats']} SATS)"
                    else:
                        self._gps["status_text"] = f"GPS LOCKED ({self._gps['sats']} SATS)"

    def start_replay(self, path: str, speed: float = 1.0, loop: bool = True) -> dict:
        if not os.path.exists(path):
            raise FileNotFoundError(f"NMEA file not found: {path}")
        self.stop_replay()
        speed_val = max(0.25, min(10.0, float(speed)))
        self._replay_stop.clear()
        with self._lock:
            self._gps["is_replay"] = True
            self._gps["is_simulated"] = False
            self._gps["replay_file"] = os.path.basename(path)
            self._gps["status_text"] = f"REPLAY OF RECORDED GPS LOG ({self._gps['sats']} SATS)"

        def _replay_worker() -> None:
            try:
                while not self._stop.is_set() and not self._replay_stop.is_set():
                    prev_utc: float | None = None
                    with open(path, "r", encoding="ascii", errors="ignore") as f:
                        for raw_line in f:
                            if self._stop.is_set() or self._replay_stop.is_set():
                                break
                            line = raw_line.strip()
                            if not line.startswith("$"):
                                continue
                            utc_s = self._nmea_utc_seconds(line)
                            if utc_s is not None and prev_utc is not None:
                                dt = utc_s - prev_utc
                                if dt < 0:
                                    dt += 86400.0
                                delay = min(5.0, dt / speed_val) if dt > 0 else 0.02
                            elif utc_s is not None:
                                delay = 0.02
                            else:
                                delay = 0.1 / speed_val
                            if utc_s is not None:
                                prev_utc = utc_s
                            if delay > 0 and self._replay_stop.wait(timeout=delay):
                                break
                            self._parse_nmea_line(line, from_replay=True)
                    if not loop:
                        break
            finally:
                with self._lock:
                    self._gps["is_replay"] = False
                    self._gps["replay_file"] = None
                    if not self._gps["connected"] and not self._gps["is_simulated"]:
                        self._gps["fix"] = False
                        self._gps["status_text"] = "NO UART GPS PORT DETECTED"

        self._replay_thread = threading.Thread(target=_replay_worker, daemon=True, name="gps-nmea-replay")
        self._replay_thread.start()
        return self.snapshot()

    def stop_replay(self) -> dict:
        self._replay_stop.set()
        t = self._replay_thread
        if t is not None and t.is_alive():
            t.join(timeout=1.0)
        self._replay_thread = None
        with self._lock:
            self._gps["is_replay"] = False
            self._gps["replay_file"] = None
            if not self._gps["connected"] and not self._gps["is_simulated"]:
                self._gps["fix"] = False
                self._gps["status_text"] = "NO UART GPS PORT DETECTED"
            elif self._gps["connected"] and not self._gps["is_simulated"]:
                self._gps["status_text"] = f"CONNECTED ({self._gps['port']}) — WAITING FOR FIX"
        return self.snapshot()

    def _gps_loop(self) -> None:
        while not self._stop.is_set():
            ports = self._candidate_gps_ports()
            if not ports:
                with self._lock:
                    self._gps["connected"] = False
                    if not self._gps["is_simulated"]:
                        self._gps["status_text"] = "NO UART GPS PORT DETECTED"
                time.sleep(3.0)
                continue

            port = ports[0]
            try:
                if serial is not None:
                    with serial.Serial(port, self.gps_baud, timeout=1.0) as ser:
                        with self._lock:
                            self._gps["connected"] = True
                            self._gps["port"] = port
                            if not self._gps["fix"]:
                                self._gps["status_text"] = f"CONNECTED ({port}) — WAITING FOR FIX"
                        while not self._stop.is_set():
                            raw = ser.readline()
                            if raw:
                                self._parse_nmea_line(raw.decode("ascii", errors="ignore"))
                elif sys.platform.startswith("linux"):
                    fd = _open_linux_serial_raw(port, self.gps_baud)
                    buf = ""
                    with self._lock:
                        self._gps["connected"] = True
                        self._gps["port"] = port
                        if not self._gps["fix"]:
                            self._gps["status_text"] = f"CONNECTED ({port}) — WAITING FOR FIX"
                    try:
                        while not self._stop.is_set():
                            try:
                                chunk = os.read(fd, 256)
                                if chunk:
                                    buf += chunk.decode("ascii", errors="ignore")
                                    while "\n" in buf:
                                        line, buf = buf.split("\n", 1)
                                        self._parse_nmea_line(line)
                                else:
                                    time.sleep(0.1)
                            except BlockingIOError:
                                time.sleep(0.1)
                    finally:
                        os.close(fd)
                else:
                    time.sleep(3.0)
            except Exception as e:
                with self._lock:
                    self._gps["connected"] = False
                    self._gps["port"] = port
                    if not self._gps["is_simulated"]:
                        self._gps["status_text"] = f"UART UNAVAILABLE ({port}): {e}"
                time.sleep(3.0)

    # ── ESP32 + Ra-02 LoRa USB Serial Bridge ─────────────────────────────────
    def _candidate_lora_ports(self) -> list[str]:
        if self.lora_port_env:
            return [self.lora_port_env]
        if sys.platform.startswith("linux"):
            return sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*"))
        return []

    def _lora_loop(self) -> None:
        while not self._stop.is_set():
            ports = self._candidate_lora_ports()
            if not ports:
                with self._lock:
                    self._lora["connected"] = False
                    self._lora["status_text"] = "ESP32 USB NOT CONNECTED"
                time.sleep(3.0)
                continue

            port = ports[0]
            try:
                if serial is not None:
                    ser = serial.Serial(port, self.lora_baud, timeout=0.5)
                    with self._lock:
                        self._lora_ser = ser
                        self._lora["connected"] = True
                        self._lora["port"] = port
                        self._lora["status_text"] = f"ESP32 + Ra-02 READY ({port})"
                    try:
                        while not self._stop.is_set():
                            raw = ser.readline()
                            if raw:
                                txt = raw.decode("ascii", errors="ignore").strip()
                                if txt:
                                    self._handle_esp32_rx(txt)
                    finally:
                        with self._lock:
                            self._lora_ser = None
                        ser.close()
                elif sys.platform.startswith("linux"):
                    fd = _open_linux_serial_raw(port, self.lora_baud)
                    buf = ""
                    with self._lock:
                        self._lora_fd = fd
                        self._lora["connected"] = True
                        self._lora["port"] = port
                        self._lora["status_text"] = f"ESP32 + Ra-02 READY ({port})"
                    try:
                        while not self._stop.is_set():
                            try:
                                chunk = os.read(fd, 256)
                                if chunk:
                                    buf += chunk.decode("ascii", errors="ignore")
                                    while "\n" in buf:
                                        line, buf = buf.split("\n", 1)
                                        if line.strip():
                                            self._handle_esp32_rx(line.strip())
                                else:
                                    time.sleep(0.1)
                            except BlockingIOError:
                                time.sleep(0.1)
                    finally:
                        with self._lock:
                            self._lora_fd = None
                        os.close(fd)
                else:
                    time.sleep(3.0)
            except Exception as e:
                with self._lock:
                    self._lora["connected"] = False
                    self._lora["port"] = port
                    self._lora["status_text"] = f"ESP32 LINK ERR ({port}): {e}"
                time.sleep(3.0)

    def _handle_esp32_rx(self, line: str) -> None:
        with self._lock:
            self._lora["last_ack"] = line[:120]
            if "RSSI:" in line.upper():
                try:
                    val = line.upper().split("RSSI:", 1)[1].split(",")[0].split()[0]
                    self._lora["rssi_dbm"] = int(float(val))
                except Exception:
                    pass

    def _write_esp32_line(self, line: str) -> tuple[bool, str | None]:
        """Write a single newline-terminated command/packet to the ESP32 USB serial."""
        try:
            data = (line.strip() + "\n").encode("ascii", errors="ignore")
            if self._lora_ser is not None:
                self._lora_ser.write(data)
                self._lora_ser.flush()
                return True, None
            if self._lora_fd is not None:
                os.write(self._lora_fd, data)
                return True, None
            return False, None
        except Exception as e:
            return False, str(e)

    def send_lora_alert(
        self,
        verdict: str,
        confidence_pct: float,
        power_w: float | None = None,
        bearing_deg: float = 0.0,
        filename: str = "",
        record_pin: bool = True,
    ) -> dict:
        with self._lock:
            lat = self._gps["lat"]
            lon = self._gps["lon"]
            sats = self._gps["sats"]
            is_sim = bool(self._gps.get("is_simulated", False))
            has_fix = bool(self._gps["fix"] and lat is not None and lon is not None)

        if not has_fix:
            return {
                "skipped": True,
                "reason": "NO_FIX",
                "packet": None,
                "sent_hw": False,
            }

        lat_str = f"{lat:.6f}"
        lon_str = f"{lon:.6f}"
        pwr_str = f"{power_w:.2f}W" if power_w is not None else "--W"
        stat_clean = verdict.upper().replace(",", " ").strip()[:24]
        sim_flag = 1 if is_sim else 0
        packet = (
            f"$LORA,LAT:{lat_str},LON:{lon_str},SATS:{sats},"
            f"STAT:{stat_clean},CONF:{confidence_pct:.1f}%,BRG:{bearing_deg:+.1f},PWR:{pwr_str},SIM:{sim_flag}"
        )

        now_mono = time.monotonic()
        with self._lock:
            elapsed = now_mono - self._last_lora_tx_mono
            if elapsed < 5.0 and stat_clean == self._last_lora_stat:
                return {
                    "skipped": True,
                    "reason": "THROTTLED_5S",
                    "packet": packet,
                    "sent_hw": False,
                }
            if elapsed < 5.0 and packet == self._last_lora_pkt:
                return {
                    "skipped": True,
                    "reason": "DUPLICATE_PACKET",
                    "packet": packet,
                    "sent_hw": False,
                }

            sent_hw, err_msg = self._write_esp32_line(packet)

            ts = datetime.now().strftime("%H:%M:%S")
            entry = {
                "time": ts,
                "packet": packet,
                "sent_hw": sent_hw,
                "error": err_msg,
                "lat": lat,
                "lon": lon,
                "is_simulated": is_sim,
                "verdict": verdict,
                "conf": round(confidence_pct, 1),
            }
            self._tx_log.appendleft(entry)
            self._lora["tx_count"] += 1
            self._lora["queued_count"] += 1
            if sent_hw:
                self._lora["sent_count"] += 1
            self._lora["last_tx_at"] = ts
            self._lora["last_packet"] = packet
            self._last_lora_tx_mono = now_mono
            self._last_lora_stat = stat_clean
            self._last_lora_pkt = packet

            if record_pin and ("DETECT" in stat_clean or "TARGET" in stat_clean):
                self._target_pins.appendleft(
                    {
                        "time": ts,
                        "lat": lat,
                        "lon": lon,
                        "verdict": verdict,
                        "conf": round(confidence_pct, 1),
                        "filename": filename,
                    }
                )

        return entry

    def set_manual_fix(self, lat: float, lon: float, sats: int = 8) -> dict:
        """Indoor lab demo override when NEO-6M cannot see open sky."""
        self.stop_replay()
        with self._lock:
            self._gps["fix"] = True
            self._gps["lat"] = round(float(lat), 6)
            self._gps["lon"] = round(float(lon), 6)
            self._gps["sats"] = int(sats)
            self._gps["alt_m"] = 920.0
            self._gps["is_simulated"] = True
            self._gps["last_nmea_at"] = datetime.now().strftime("%H:%M:%S")
            self._gps["status_text"] = f"INDOOR LAB FIX ({sats} SATS)"
        return self.snapshot()

    def send_rover_cmd(self, cmd: str, source: str = "wasd") -> dict:
        """Send a drive command (f/b/l/r/s or speed N) to ESP32 over USB Serial."""
        cmd_clean = str(cmd or "s").strip().lower()
        labels = {
            "f": "FORWARD",
            "forward": "FORWARD",
            "b": "BACKWARD",
            "backward": "BACKWARD",
            "l": "STEER LEFT",
            "left": "STEER LEFT",
            "r": "STEER RIGHT",
            "right": "STEER RIGHT",
            "s": "STOP",
            "stop": "STOP",
        }
        with self._lock:
            if cmd_clean.startswith("speed "):
                try:
                    spd = max(0, min(255, int(cmd_clean.split()[1])))
                    cmd_clean = f"speed {spd}"
                    self._rover["speed"] = spd
                    label = f"SPEED {spd}"
                except Exception:
                    return dict(self._rover)
            elif cmd_clean in labels:
                short = cmd_clean[0] if cmd_clean != "stop" else "s"
                label = labels[cmd_clean]
                cmd_clean = short
            else:
                return dict(self._rover)

            sent_hw, _ = self._write_esp32_line(cmd_clean)
            self._rover["last_cmd"] = cmd_clean
            self._rover["last_cmd_label"] = label
            self._rover["last_cmd_at"] = datetime.now().strftime("%H:%M:%S")
            self._rover["source"] = source
            self._rover["sent_hw"] = sent_hw
            return dict(self._rover)

    def _autotrack_heartbeat_loop(self) -> None:
        """Re-send current Auto-Track direction every 120 ms while a target is tracked.
        If no step_autotrack call arrives for > 500 ms, send 's' and clear target state."""
        while not self._stop.is_set():
            time.sleep(0.12)
            with self._lock:
                active = bool(self._rover.get("autotrack"))
                cmd = self._autotrack_cmd
                last_step = self._last_autotrack_step_mono
            if not active or cmd not in ("f", "l", "r"):
                continue
            if (time.monotonic() - last_step) > 0.5:
                with self._lock:
                    self._autotrack_cmd = "s"
                self.send_rover_cmd("s", source="autotrack_timeout")
            else:
                self.send_rover_cmd(cmd, source="autotrack_hb")

    def set_autotrack(self, enabled: bool) -> dict:
        with self._lock:
            self._rover["autotrack"] = bool(enabled)
            if not enabled:
                self._autotrack_cmd = "s"
                self._last_autotrack_step_mono = 0.0
        if not enabled:
            self.send_rover_cmd("s", source="autotrack_off")
        return self.snapshot()

    def step_autotrack(self, detected: bool, bearing_deg: float) -> dict | None:
        now_mono = time.monotonic()
        with self._lock:
            if not self._rover["autotrack"]:
                return None
            self._last_autotrack_step_mono = now_mono
            deadzone = float(self._rover["deadzone_deg"])
        if not detected:
            cmd = "s"
        elif bearing_deg < -deadzone:
            cmd = "l"
        elif bearing_deg > deadzone:
            cmd = "r"
        else:
            cmd = "f"
        with self._lock:
            self._autotrack_cmd = cmd
        return self.send_rover_cmd(cmd, source="autotrack")

    def snapshot(self) -> dict:
        with self._lock:
            motor_conn = bool(self._lora_ser is not None or self._lora_fd is not None)
            rover_copy = dict(self._rover)
            rover_copy["motor_connected"] = motor_conn
            return {
                "gps": dict(self._gps),
                "lora": dict(self._lora),
                "rover": rover_copy,
                "tx_log": list(self._tx_log)[:12],
                "target_pins": list(self._target_pins)[:20],
            }
