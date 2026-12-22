import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


def test_shutdown_bounds_incomplete_upload_removes_partial_and_releases_service_lock(tmp_path):
    # Real HTTP server and OS instance lock; no neural model is needed for an unfinished upload.
    code = '''from types import SimpleNamespace
import beautystudio.server as service
service.Engines = lambda device: SimpleNamespace(heal=SimpleNamespace(provider="fixture"), close=lambda: None)
service.serve("cpu")
'''
    environment = {**os.environ, 'BEAUTY_STUDIO_DATA': str(tmp_path), 'PYTHONUTF8': '1'}
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    process, stalled = None, None

    def request(connection, route, method='GET', payload=None):
        req = Request(f'http://127.0.0.1:{connection["port"]}' + route, data=payload, method=method,
                      headers={'Authorization': 'Bearer ' + connection['token'], 'Content-Type': 'application/json'})
        with urlopen(req, timeout=3) as response:
            return json.load(response)

    def start(log):
        child = subprocess.Popen([sys.executable, '-c', code], cwd=Path(__file__).resolve().parents[1],
                                 env=environment, stdout=log, stderr=log, creationflags=flags)
        try:
            end = time.monotonic() + 20
            while time.monotonic() < end:
                assert child.poll() is None, 'Isolated service exited before readiness.'
                try:
                    connection = json.loads((tmp_path / 'connection.json').read_text(encoding='utf-8'))
                    request(connection, '/v1/health')
                    return child, connection
                except (OSError, URLError):
                    time.sleep(.05)
            raise AssertionError('Isolated service did not become ready.')
        except BaseException:
            child.kill()
            child.wait(timeout=10)
            raise

    with (tmp_path / 'service-test.log').open('wb') as log:
        try:
            process, connection = start(log)
            job = request(connection, '/v1/jobs', 'POST', b'{}')
            directory = Path(job['directory'])
            assert directory.resolve().is_relative_to(tmp_path.resolve())
            stalled = socket.create_connection(('127.0.0.1', connection['port']), timeout=3)
            header = (f'PUT /v1/jobs/{job["id"]}/upload/input HTTP/1.1\r\n'
                      f'Host: 127.0.0.1:{connection["port"]}\r\n'
                      f'Authorization: Bearer {connection["token"]}\r\n'
                      'Content-Type: image/png\r\nContent-Length: 1024\r\n\r\n')
            stalled.sendall(header.encode('ascii') + b'\x89')
            end = time.monotonic() + 5
            while not list(directory.glob('upload-*.part')) and time.monotonic() < end:
                time.sleep(.02)
            assert list(directory.glob('upload-*.part')), 'Partial upload never reached the server.'
            request(connection, '/v1/shutdown', 'POST', b'{}')
            assert process.wait(timeout=15) == 0
            assert not (tmp_path / 'connection.json').exists()
            assert not list(directory.glob('upload-*.part'))
            assert not (directory / 'input.png').exists()
            stalled.close()
            stalled = None
            # A second instance in the same data directory proves that the OS lock was released.
            process, connection = start(log)
            request(connection, '/v1/shutdown', 'POST', b'{}')
            assert process.wait(timeout=10) == 0
        finally:
            if stalled is not None:
                stalled.close()
            if process is not None and process.poll() is None:
                process.kill()
                process.wait(timeout=10)
