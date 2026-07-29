#!/usr/bin/env python3
"""USB serial <-> UDP gateway with a Raspberry Pi-local safe-zero watchdog."""

from __future__ import annotations

import argparse
import json
import math
import socket
import time
from pathlib import Path

import yaml


REQUIRED_TELEMETRY = {
    "type", "protocol_version", "session_id", "sequence", "ts_unix",
    "speed_kmh", "soc", "batt_current_a", "batt_voltage_v", "lat", "lon",
}


def load_config(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if int(cfg.get("schema_version", 0)) != 1:
        raise ValueError("gateway schema_version must be 1")
    device = str(cfg.get("serial", {}).get("device", ""))
    if not device or "REPLACE_ME" in device:
        raise ValueError("serial.device must be a stable /dev/serial/by-id path")
    allowed = str(cfg.get("network", {}).get("allowed_pc_host", ""))
    if not allowed or "REPLACE_ME" in allowed:
        raise ValueError("network.allowed_pc_host is required")
    return cfg


def validate_telemetry(payload: dict, version: int) -> tuple[bool, str]:
    missing = sorted(REQUIRED_TELEMETRY - set(payload))
    if missing:
        return False, f"missing fields: {missing}"
    if payload.get("type") not in {"solar_state", "vehicle_state"}:
        return False, "invalid telemetry type"
    if int(payload.get("protocol_version", 0)) != version:
        return False, "protocol version mismatch"
    for key in ("ts_unix", "speed_kmh", "soc", "batt_current_a", "batt_voltage_v", "lat", "lon"):
        try:
            if not math.isfinite(float(payload[key])):
                raise ValueError
        except Exception:
            return False, f"{key} must be finite"
    return True, "valid"


def safe_command(reason: str) -> dict:
    return {
        "type": "planner_command",
        "protocol_version": 2,
        "planner": {
            "speed_cmd_kmh": 0.0,
            "upper_speed_cmd_kmh": 0.0,
            "drive_mode": "stop",
            "command_valid": False,
            "advisory_only": True,
            "reason": reason,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/rpi_gateway.yaml")
    parser.add_argument("--check", action="store_true", help="validate configuration without opening hardware")
    args = parser.parse_args()
    cfg = load_config(Path(args.config))
    if args.check:
        print(json.dumps({"gate_pass": True, "config": args.config}, ensure_ascii=False))
        return 0
    try:
        import serial
    except ImportError as exc:
        raise RuntimeError("install pyserial on the Raspberry Pi: python3 -m pip install pyserial") from exc

    serial_cfg = cfg["serial"]
    net = cfg["network"]
    safety = cfg["safety"]
    version = int(cfg["protocol"]["version"])
    port = serial.Serial(
        str(serial_cfg["device"]),
        int(serial_cfg.get("baudrate", 115200)),
        timeout=float(serial_cfg.get("timeout_sec", 0.1)),
    )
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind((str(net["command_bind_host"]), int(net["command_bind_port"])))
    rx.setblocking(False)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    telemetry_target = (str(net["pc_host"]), int(net["pc_telemetry_port"]))
    allowed_pc = str(net["allowed_pc_host"])
    timeout_sec = max(0.1, float(safety.get("command_timeout_sec", 2.5)))
    resend_sec = max(0.05, float(safety.get("safe_resend_period_sec", 0.2)))
    last_command = float("-inf")
    last_safe_send = float("-inf")
    session = ""
    sequence = -1

    while True:
        line = port.readline()
        if line:
            try:
                payload = json.loads(line.decode("utf-8"))
                valid, _reason = validate_telemetry(payload, version)
                if valid:
                    tx.sendto(json.dumps(payload, separators=(",", ":")).encode("utf-8"), telemetry_target)
            except Exception:
                pass
        try:
            packet, addr = rx.recvfrom(4096)
        except BlockingIOError:
            packet = None
        if packet is not None and addr[0] == allowed_pc:
            try:
                command = json.loads(packet.decode("utf-8"))
                incoming_session = str(command.get("session_id", ""))
                incoming_sequence = int(command.get("sequence", -1))
                ordered = incoming_session != session or incoming_sequence > sequence
                fresh = float(command.get("expires_at_unix", 0.0)) >= time.time()
                advisory = bool(command.get("planner", {}).get("advisory_only", False))
                if command.get("type") == "planner_command" and int(command.get("protocol_version", 0)) == version and ordered and fresh and advisory:
                    session, sequence = incoming_session, incoming_sequence
                    port.write(json.dumps(command, separators=(",", ":")).encode("utf-8") + b"\n")
                    last_command = time.monotonic()
            except Exception:
                pass
        now = time.monotonic()
        if now - last_command > timeout_sec and now - last_safe_send >= resend_sec:
            port.write(json.dumps(safe_command("gateway_watchdog"), separators=(",", ":")).encode("utf-8") + b"\n")
            last_safe_send = now


if __name__ == "__main__":
    raise SystemExit(main())
