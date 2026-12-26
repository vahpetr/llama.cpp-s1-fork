"""With a local CPU test model: python3 tests/test-device-lost-http.py bin/test-device-lost model.gguf"""
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time


def check(body):
    err = json.loads(body)["error"]
    assert err["reason"] == "device_lost" and err["retryable"] is False
    assert err["code"] == 503 and err["type"] == "unavailable_error"


def exercise(path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.argv[1], "--test-server", "--host", "127.0.0.1", "--port", str(port),
               "-m", sys.argv[2], "-ngl", "0", "--device", "none", "-c", "2048",
               "-np", "1", "-t", "1", "--threads-http", "8", "--no-webui", "--no-warmup",
               "--cache-ram", "0", "--cache-disk", str(path), "--cache-disk-gib", "1",
               "--cache-disk-min-tokens", "1"]
    log = tempfile.TemporaryFile()
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                            stderr=log, env=dict(os.environ, VK_DRIVER_FILES="/dev/null"))

    def request(stream=None, conversation=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        if stream is None:
            conn.request("GET", "/health")
        else:
            body = {"prompt": "Synthetic test 1 2 3 4 5", "max_tokens": 1024, "stream": stream,
                    "ignore_eos": True, "temperature": 0}
            headers = {"Content-Type": "application/json"}
            if conversation:
                headers["X-Conversation-Id"] = conversation
            conn.request("POST", "/v1/completions", json.dumps(body), headers)
        response = conn.getresponse()
        if stream:
            return conn, response
        try:
            return response.status, response.read()
        finally:
            conn.close()

    try:
        for _ in range(500):
            assert proc.poll() is None, "CPU test server startup failed"
            try:
                if request()[0] == 200:
                    break
            except OSError:
                pass
            time.sleep(.025)
        else:
            raise RuntimeError("no healthy server")
        conn, response = request(True, "cpu-fault-test")
        assert response.status == 200 and response.readline().startswith(b"data: ")
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            pending = [pool.submit(request, stream) for stream in (False, True)]
            time.sleep(.08)  # both readers waiting for the occupied slot
            assert not any(f.done() for f in pending)
            before = {p.relative_to(path): p.stat().st_size for p in path.rglob("*") if p.is_file()}
            begin = time.monotonic()
            proc.stdin.write(b"X")
            proc.stdin.flush()
            for _ in range(100):
                status, body = request()
                if status == 503:
                    break
                time.sleep(.005)
            assert status == 503, "terminal backend still reports healthy"
            check(body)
            proc.send_signal(signal.SIGTERM)
            time.sleep(.025)
            proc.send_signal(signal.SIGTERM)
            status, body = pending[0].result(timeout=1)
            assert status == 503
            check(body)
            conn2, stream2 = pending[1].result(timeout=1)
            assert stream2.status == 503
            check(stream2.read())
            conn2.close()
            status, body = request(False)
            assert status == 503
            check(body)
            tail = response.read()
            conn.close()
            assert b"[DONE]" not in tail
            errors = [line[6:] for line in tail.splitlines() if line.startswith(b"data: ") and b'"error"' in line]
            assert len(errors) == 1
            check(errors[0])
            assert proc.wait(timeout=2) == 70 and time.monotonic() - begin < 2
            log.seek(0)
            assert b"to the disk cache before exit" not in log.read()
            assert before == {p.relative_to(path): p.stat().st_size for p in path.rglob("*") if p.is_file()}
            print("OK: CPU terminal fault, health, pending POST+SSE, active SSE, SIGTERM x2, no save, exit 70")
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        if sys.exc_info()[0]:
            log.seek(0)
            print(log.read()[-1600:].decode(errors="replace"), file=sys.stderr)
        log.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exercise(Path(tmp))
