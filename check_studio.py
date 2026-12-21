"""Test an isolated Studio server with Qwen3 0.6B. Python 3.10+, standard library only."""
import json
import os
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import urllib.error


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def main(exe, model):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(32)
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(route, data=None):
        payload = None if data is None else json.dumps(data).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", payload,
                                     {"Content-Type": "application/json"})
        with client.open(req, timeout=60) as response:
            return json.load(response)

    def generate():
        result = request("completion", {"prompt": "The sky is blue. " * 280,
                         "temperature": 0, "n_predict": 4, "cache_prompt": True})
        check(result["tokens_predicted"] > 0, "no completion")
        return result["timings"]["cache_n"], result["content"]

    env = dict(os.environ, PS_CVEC_SESSION=key, PS_KV_PREFIX="1")
    with tempfile.TemporaryDirectory() as tmp:
        vector = Path(tmp) / "test.gguf"
        header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, 11) + b"direction.1"
        header += struct.pack("<IQIQ", 1, 1024, 0, 0)
        vector.write_bytes(header.ljust((len(header)+31)//32*32, b"\0")
                           + struct.pack("<1024f", 1.0, *([0.0]*1023)))
        cmd = [exe, "-m", model, "--host", "127.0.0.1", "--port", str(port),
               "-c", "4096", "--parallel", "1", "--cache-ram", "0", "-ngl", "99"]
        proc = subprocess.Popen(cmd, env=env)
        try:
            for _ in range(180):
                check(proc.poll() is None, "server exited")
                try:
                    if request("health").get("status") == "ok":
                        break
                except OSError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("server startup")
            cold, original = generate()
            warm, _ = generate()
            check(warm > cold, "prefix not reused")
            print("cold / warm cache", cold, warm)
            try:
                request("control-vectors", {"key": "invalid", "config": {}})
            except urllib.error.HTTPError as exc:
                check(exc.code in (400, 401, 403), "unexpected HTTP status")
            else:
                raise RuntimeError("invalid session accepted")
            for mode, count in [("add", 1), ("project", 1), ("project-style", 2), ("add", 0)]:
                config = {"mode": mode, "start": 1, "end": 1,
                          "vectors": [{"file": str(vector), "scale": 0.25}] * count}
                request("control-vectors", {"key": key, "config": config})
                reused, answer = generate()
                print(mode, count, "cache after switch", reused)
                check(reused == 0, "stale KV")
            check(answer == original, "baseline did not return")
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=15)


if __name__ == "__main__":
    main(*sys.argv[1:])
