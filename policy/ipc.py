# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Unix-socket link between the LIBERO evaluator and the vLLM server (stdlib only).

Wire format: 8-byte big-endian header length, UTF-8 JSON header (with ``blob_sizes``), raw byte blobs.
"""

from __future__ import annotations

import json
import socket
import struct
import time

_LEN = struct.Struct(">Q")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("peer closed the connection")
        got += k
    return bytes(buf)


def send_msg(sock: socket.socket, header: dict, blobs=()) -> None:
    raw = json.dumps(dict(header, blob_sizes=[len(b) for b in blobs])).encode()
    sock.sendall(_LEN.pack(len(raw)) + raw + b"".join(blobs))


def recv_msg(sock: socket.socket) -> tuple[dict, list[bytes]]:
    (n,) = _LEN.unpack(_recv_exact(sock, _LEN.size))
    header = json.loads(_recv_exact(sock, n))
    blobs = [_recv_exact(sock, size) for size in header.pop("blob_sizes", [])]
    return header, blobs


class PlanClient:
    """One plan request per call: raw RGB images, instruction and optional forced start."""

    def __init__(self, path: str, return_prompt: bool = False) -> None:
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.connect(path)
        self.return_prompt = bool(return_prompt)
        self.timings: list[dict] = []
        self.last_marks: list = []
        self.last_reply: dict = {}

    def _call(self, header: dict, images) -> dict:
        rgb = [im.convert("RGB") for im in images]
        header = dict(header, shapes=[[im.height, im.width] for im in rgb])
        send_msg(self.sock, header, [im.tobytes() for im in rgb])
        return recv_msg(self.sock)[0]

    def plan(self, images, instruction: str, prefix: str = "") -> str:
        """Plan text including ``prefix``; appends the call's timing to ``timings``."""
        t0 = time.perf_counter()
        req = {"op": "generate", "instruction": instruction, "prefix": prefix}
        if self.return_prompt:
            req["return_prompt"] = True
        reply = self._call(req, images)
        entry = {
            "round_trip_s": time.perf_counter() - t0,
            "seconds": reply["seconds"],
            "first_keyframe_s": reply["first_keyframe_s"],
            "tokens": reply["tokens"],
            "forced_start": bool(prefix),
            "runaway": reply.get("finish") == "length",
        }
        if "think_seconds" in reply:
            entry["think_seconds"] = reply["think_seconds"]
            entry["think_tokens"] = reply.get("think_tokens", 0)
        self.timings.append(entry)
        self.last_marks = reply.get("marks", [])
        self.last_reply = reply
        return prefix + reply["text"]

    def prefetch(self, images) -> None:
        """Encode future history frames so a later request reuses their encoder output."""
        self._call({"op": "prefetch"}, images)

    def shutdown(self) -> None:
        send_msg(self.sock, {"op": "shutdown"})
        recv_msg(self.sock)
