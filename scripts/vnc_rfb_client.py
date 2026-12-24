"""Minimal RFB 3.8 client for controlling the local DPABI VNC session."""

from __future__ import annotations

import argparse
from pathlib import Path
import socket
import struct
import time

from PIL import Image


KEYSYMS = {
    "backspace": 0xFF08,
    "tab": 0xFF09,
    "enter": 0xFF0D,
    "escape": 0xFF1B,
    "home": 0xFF50,
    "left": 0xFF51,
    "up": 0xFF52,
    "right": 0xFF53,
    "down": 0xFF54,
    "delete": 0xFFFF,
    "shift": 0xFFE1,
    "ctrl": 0xFFE3,
    "alt": 0xFFE9,
}


def decode_bgrx(data: bytes, width: int, height: int) -> Image.Image:
    expected = width * height * 4
    if len(data) != expected:
        raise ValueError(f"Expected {expected} pixel bytes, received {len(data)}")
    return Image.frombytes("RGB", (width, height), data, "raw", "BGRX")


def pointer_event(mask: int, x: int, y: int) -> bytes:
    return struct.pack(">BBHH", 5, mask, x, y)


def key_event(down: bool, keysym: int) -> bytes:
    return struct.pack(">BBHI", 4, int(down), 0, keysym)


def _recv_exact(stream: socket.socket, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.recv(remaining)
        if not chunk:
            raise ConnectionError("VNC server closed the connection")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


class RfbClient:
    def __init__(self, host: str, port: int, timeout: float = 30.0) -> None:
        self.stream = socket.create_connection((host, port), timeout=timeout)
        self.stream.settimeout(timeout)
        self.width = 0
        self.height = 0
        self.name = ""
        self._handshake()

    def close(self) -> None:
        self.stream.close()

    def __enter__(self) -> "RfbClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _handshake(self) -> None:
        version = _recv_exact(self.stream, 12)
        if not version.startswith(b"RFB 003."):
            raise RuntimeError(f"Unsupported RFB banner: {version!r}")
        self.stream.sendall(b"RFB 003.008\n")

        security_count = _recv_exact(self.stream, 1)[0]
        if security_count == 0:
            reason_length = struct.unpack(">I", _recv_exact(self.stream, 4))[0]
            reason = _recv_exact(self.stream, reason_length).decode(errors="replace")
            raise RuntimeError(f"VNC security negotiation failed: {reason}")
        security_types = _recv_exact(self.stream, security_count)
        if 1 not in security_types:
            raise RuntimeError(f"VNC server does not allow no-auth: {security_types!r}")
        self.stream.sendall(b"\x01")
        security_result = struct.unpack(">I", _recv_exact(self.stream, 4))[0]
        if security_result != 0:
            raise RuntimeError(f"VNC authentication failed with code {security_result}")

        self.stream.sendall(b"\x01")
        header = _recv_exact(self.stream, 24)
        self.width, self.height = struct.unpack(">HH", header[:4])
        name_length = struct.unpack(">I", header[20:24])[0]
        self.name = _recv_exact(self.stream, name_length).decode(errors="replace")

        pixel_format = struct.pack(
            ">BBBBHHHBBBxxx",
            32,
            24,
            0,
            1,
            255,
            255,
            255,
            16,
            8,
            0,
        )
        self.stream.sendall(b"\x00\x00\x00\x00" + pixel_format)
        self.stream.sendall(struct.pack(">BBHi", 2, 0, 1, 0))

    def screenshot(self) -> Image.Image:
        self.stream.sendall(
            struct.pack(">BBHHHH", 3, 0, 0, 0, self.width, self.height)
        )
        framebuffer = Image.new("RGB", (self.width, self.height))
        while True:
            message_type = _recv_exact(self.stream, 1)[0]
            if message_type == 0:
                _recv_exact(self.stream, 1)
                rectangle_count = struct.unpack(">H", _recv_exact(self.stream, 2))[0]
                for _ in range(rectangle_count):
                    x, y, width, height, encoding = struct.unpack(
                        ">HHHHi", _recv_exact(self.stream, 12)
                    )
                    if encoding != 0:
                        raise RuntimeError(f"Unexpected VNC encoding: {encoding}")
                    raw = _recv_exact(self.stream, width * height * 4)
                    framebuffer.paste(decode_bgrx(raw, width, height), (x, y))
                return framebuffer
            if message_type == 2:
                continue
            if message_type == 3:
                _recv_exact(self.stream, 3)
                length = struct.unpack(">I", _recv_exact(self.stream, 4))[0]
                _recv_exact(self.stream, length)
                continue
            raise RuntimeError(f"Unexpected VNC server message: {message_type}")

    def click(self, x: int, y: int) -> None:
        self.stream.sendall(pointer_event(0, x, y))
        self.stream.sendall(pointer_event(1, x, y))
        time.sleep(0.08)
        self.stream.sendall(pointer_event(0, x, y))

    def double_click(self, x: int, y: int) -> None:
        self.click(x, y)
        time.sleep(0.12)
        self.click(x, y)

    def press(self, keysym: int) -> None:
        self.stream.sendall(key_event(True, keysym))
        self.stream.sendall(key_event(False, keysym))

    def type_text(self, value: str, delay: float = 0.08) -> None:
        for character in value:
            self.press(ord(character))
            time.sleep(delay)

    def hotkey(self, keysyms: list[int]) -> None:
        for keysym in keysyms:
            self.stream.sendall(key_event(True, keysym))
        for keysym in reversed(keysyms):
            self.stream.sendall(key_event(False, keysym))


def _keysym(value: str) -> int:
    lowered = value.casefold()
    if lowered in KEYSYMS:
        return KEYSYMS[lowered]
    if len(value) == 1:
        return ord(value)
    raise ValueError(f"Unknown key name: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    subparsers = parser.add_subparsers(dest="action", required=True)

    screenshot = subparsers.add_parser("screenshot")
    screenshot.add_argument("output", type=Path)

    click = subparsers.add_parser("click")
    click.add_argument("x", type=int)
    click.add_argument("y", type=int)

    double_click = subparsers.add_parser("double-click")
    double_click.add_argument("x", type=int)
    double_click.add_argument("y", type=int)

    text = subparsers.add_parser("type")
    text.add_argument("value")

    press = subparsers.add_parser("press")
    press.add_argument("key")

    hotkey = subparsers.add_parser("hotkey")
    hotkey.add_argument("keys", nargs="+")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with RfbClient(args.host, args.port) as client:
        if args.action == "screenshot":
            args.output.parent.mkdir(parents=True, exist_ok=True)
            client.screenshot().save(args.output)
            print(f"saved={args.output} size={client.width}x{client.height}")
        elif args.action == "click":
            client.click(args.x, args.y)
        elif args.action == "double-click":
            client.double_click(args.x, args.y)
        elif args.action == "type":
            client.type_text(args.value)
        elif args.action == "press":
            client.press(_keysym(args.key))
        elif args.action == "hotkey":
            client.hotkey([_keysym(key) for key in args.keys])
        if args.action != "screenshot":
            time.sleep(0.5)


if __name__ == "__main__":
    main()
