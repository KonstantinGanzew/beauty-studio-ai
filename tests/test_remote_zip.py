import io
import re
import zipfile

import pytest

from training.remote_zip import RemoteZipReader


def server(monkeypatch, payload, fault=None):
    calls = []

    def open_range(request, timeout):
        start, end = map(int, re.fullmatch(r'bytes=(\d+)-(\d+)', request.get_header('Range')).groups())
        calls.append(request)
        response = io.BytesIO(payload[start:end + 1])
        response.status = 200 if fault == 'full' else 206
        response.headers = {'Content-Range': f'bytes {start}-{end}/{len(payload)}',
                            'ETag': 'changed' if fault == 'etag' and len(calls) > 1 else 'stable'}
        return response

    monkeypatch.setattr('training.remote_zip.urlopen', open_range)
    return calls


def test_random_access_zip_round_trip_and_closed_stream(monkeypatch):
    buffer = io.BytesIO()
    payload = bytes(range(256)) * 100
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('folder/sample.bin', payload)
    calls = server(monkeypatch, buffer.getvalue())
    remote = RemoteZipReader('https://example.test/data.zip', block_size=4096)
    with zipfile.ZipFile(remote) as archive:
        assert archive.read('folder/sample.bin') == payload
    assert remote.transferred_bytes < 2 * len(buffer.getvalue())
    assert all(call.get_header('If-match') == 'stable' for call in calls[1:])
    remote.close()
    for action in (remote.read, remote.tell, lambda: remote.seek(0)):
        with pytest.raises(ValueError):
            action()


@pytest.mark.parametrize('fault', ['full', 'etag'])
def test_range_response_or_archive_change_is_rejected(monkeypatch, fault):
    server(monkeypatch, b'a' * 8192, fault)
    with pytest.raises(ValueError):
        with RemoteZipReader('https://example.test/data.zip', block_size=4096) as remote:
            remote.read(10)


def test_transient_dns_failure_retries_identical_range_without_weakening_validation(monkeypatch):
    from urllib.error import URLError
    import training.remote_zip as module
    calls = server(monkeypatch, b'a' * 8192)
    original = module.urlopen
    attempts, delays = [], []

    def intermittent(request, timeout):
        attempts.append(request.get_header('Range'))
        if len(attempts) < 3:
            raise URLError('temporary DNS failure')
        return original(request, timeout)

    monkeypatch.setattr(module, 'urlopen', intermittent)
    monkeypatch.setattr(module.time, 'sleep', delays.append)
    with RemoteZipReader('https://example.test/data.zip', block_size=4096) as remote:
        assert remote.read(10) == b'a' * 10
        assert remote.retries == 2
    assert attempts[:3] == ['bytes=0-0'] * 3 and delays == [1, 2]
    assert len(calls) == 2


@pytest.mark.parametrize('code,header', [(401, ''), (403, ''), (429, '90'), (503, 'Wed, 21 Oct 2037 07:28:00 GMT')])
def test_access_denials_and_long_retry_windows_are_not_retried(monkeypatch, code, header):
    from urllib.error import HTTPError
    import training.remote_zip as module
    calls = []

    def unavailable(request, timeout):
        calls.append(request)
        raise HTTPError(request.full_url, code, 'unavailable', {'Retry-After': header}, None)

    monkeypatch.setattr(module, 'urlopen', unavailable)
    with pytest.raises(HTTPError):
        RemoteZipReader('https://example.test/data.zip')
    assert len(calls) == 1
