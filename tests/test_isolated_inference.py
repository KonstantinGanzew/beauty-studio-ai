from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import uuid

from fastapi.testclient import TestClient
from PIL import Image
import pytest

from beautystudio.engines import Cancelled
from beautystudio.inference_worker import PREFIX
from beautystudio.isolated_inference import IsolatedInference, WorkerExited
from beautystudio.jobs import JobManager
from beautystudio.pipeline import RunOptions
from beautystudio.server import create_app
from test_pipeline import fake_engines

FIXTURE = Path(__file__).parent / 'fixtures/inference_process.py'


def runner(root, behavior, device='auto'):
    root.mkdir(exist_ok=True)
    return IsolatedInference(root, device=device, cancel_grace=.1,
                             worker_command=lambda selected: [sys.executable, str(FIXTURE), '--jobs', str(root),
                                                               '--device', selected, '--behavior', behavior])


def job(root):
    directory = root / uuid.uuid4().hex
    directory.mkdir()
    Image.new('RGB', (32, 32), (50, 80, 120)).save(directory / 'input.png')
    return directory


def wait_for(predicate, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(.01)
    raise AssertionError('Expected process/job state did not arrive.')


def starts(root):
    return [json.loads(line) for line in (root / 'starts.jsonl').read_text(encoding='utf-8').splitlines()]


def test_native_exit_retries_once_on_cpu_reuses_worker_and_reports_recovery(tmp_path):
    service = runner(tmp_path, 'crash-auto')
    try:
        first = job(tmp_path)
        report = service.run(first, RunOptions(module='skin_mask'), threading.Event(), lambda *args: None)
        attempts = report['inference_worker']['attempts']
        assert [item['device'] for item in attempts] == ['auto', 'cpu']
        assert attempts[0]['exit_code'] == 37 and attempts[1]['status'] == 'done'
        assert report['warnings'] and json.loads((first / 'report.json').read_text(encoding='utf-8')) == report
        assert (first / 'result.png').read_bytes() == (first / 'input.png').read_bytes()
        second = service.run(job(tmp_path), RunOptions(module='skin_mask'), threading.Event(), lambda *args: None)
        assert second['inference_worker']['attempts'] == [{'pid': attempts[1]['pid'], 'device': 'cpu', 'status': 'done'}]
        assert len(starts(tmp_path)) == 2
    finally:
        process = service.process
        service.close()
        assert process is None or process.poll() is not None


@pytest.mark.parametrize('device,expected_starts', [('auto', 2), ('cpu', 1)])
def test_cpu_exit_is_terminal_without_retry_loop(tmp_path, device, expected_starts):
    service = runner(tmp_path, 'crash-both', device)
    try:
        directory = job(tmp_path)
        with pytest.raises(WorkerExited) as error:
            service.run(directory, RunOptions(module='skin_mask'), threading.Event(), lambda *args: None)
        assert error.value.device == 'cpu' and error.value.code == 38
        assert len(starts(tmp_path)) == expected_starts and service.process is None
        assert not (directory / 'report.json').exists()
    finally:
        service.close()


@pytest.mark.parametrize('behavior', ['hang', 'cooperative'])
def test_cancel_is_bounded_and_never_retried_on_cpu(tmp_path, behavior):
    service = runner(tmp_path, behavior)
    cancelled, processing = threading.Event(), threading.Event()
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(service.run, job(tmp_path), RunOptions(module='skin_mask'), cancelled,
                                     lambda *args: processing.set())
            assert processing.wait(10)
            process = service.process
            cancelled.set()
            with pytest.raises(Cancelled):
                future.result(timeout=5)
            assert len(starts(tmp_path)) == 1 and not service.recovered
            if behavior == 'hang':
                assert process.poll() is not None and service.process is None
    finally:
        cancelled.set()
        service.close()


@pytest.mark.parametrize('behavior,error', [('error', ValueError), ('wrong-id', RuntimeError)])
def test_validation_and_protocol_errors_are_not_device_retries(tmp_path, behavior, error):
    service = runner(tmp_path, behavior)
    try:
        with pytest.raises(error):
            service.run(job(tmp_path), RunOptions(module='skin_mask'), threading.Event(), lambda *args: None)
        assert len(starts(tmp_path)) == 1 and service.process is None
    finally:
        service.close()


def test_diagnostics_cannot_block_pipe_and_shutdown_is_idempotent(tmp_path):
    service = runner(tmp_path, 'stderr')
    try:
        service.run(job(tmp_path), RunOptions(module='skin_mask'), threading.Event(), lambda *args: None)
        assert len(service.stderr_tail) <= 32
        process = service.process
        service.close()
        service.close()
        assert process.poll() == 0
    finally:
        service.close()


def test_cancel_before_start_never_creates_worker(tmp_path):
    service = runner(tmp_path, 'crash-auto')
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(Cancelled):
        service.run(job(tmp_path), RunOptions(module='skin_mask'), cancel, lambda *args: None)
    assert service.process is None and not (tmp_path / 'starts.jsonl').exists()


def test_manager_shutdown_terminates_unresponsive_child_and_finishes_job(tmp_path):
    service = runner(tmp_path, 'hang')
    manager = JobManager(tmp_path, fake_engines(), runner=service)
    identifier = manager.create()['id']
    Image.new('RGB', (32, 32)).save(tmp_path / identifier / 'input.png')
    manager.submit(identifier, RunOptions(module='skin_mask'))
    try:
        wait_for(lambda: manager.snapshot(identifier)['progress'] == .5)
        process = service.process
        started = time.monotonic()
        manager.close()
        assert time.monotonic() - started < 5
        assert process.poll() is not None
        assert manager.snapshot(identifier)['state'] == 'cancelled'
        assert len(starts(tmp_path)) == 1
    finally:
        manager.close()


def test_http_survives_child_exit_and_hides_partial_results_until_cpu_completion(tmp_path):
    root = tmp_path / 'jobs'
    service = runner(root, 'crash-auto-hold-cpu')
    manager = JobManager(root, fake_engines(), runner=service)
    with TestClient(create_app(manager, 'fixture-token')) as client:
        client.headers['Authorization'] = 'Bearer fixture-token'
        identifier = client.post('/v1/jobs').json()['id']
        directory = root / identifier
        Image.new('RGB', (32, 32), (50, 80, 120)).save(directory / 'input.png')
        assert client.post(f'/v1/jobs/{identifier}/run', json={'module': 'skin_mask'}).status_code == 200
        wait_for(lambda: (root / 'starts.jsonl').exists() and len(starts(root)) == 2
                 and client.get(f'/v1/jobs/{identifier}').json()['progress'] == .5)
        assert client.get('/v1/health').json()['inference_isolated']
        assert client.get(f'/v1/jobs/{identifier}/files/result.png').status_code == 409
        assert client.delete(f'/v1/jobs/{identifier}').status_code == 409
        (directory / 'continue-fixture').touch()
        result = wait_for(lambda: (value if (value := client.get(f'/v1/jobs/{identifier}').json())['state'] == 'done' else None))
        assert result['report']['inference_worker']['device'] == 'cpu'
        assert client.get('/v1/health').json()['heal_provider'] == 'cpu'
        assert client.get(f'/v1/jobs/{identifier}/files/result.png').content == (directory / 'input.png').read_bytes()


def test_actual_worker_exits_when_service_pipe_is_closed(tmp_path):
    command = [sys.executable, '-m', 'beautystudio.inference_worker', '--jobs', str(tmp_path),
               '--models', str(tmp_path), '--device', 'cpu']
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding='utf-8', env={**os.environ, 'PYTHONUTF8': '1'},
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    try:
        events = queue.Queue()
        threading.Thread(target=lambda: events.put(process.stdout.readline()), daemon=True).start()
        ready = events.get(timeout=10)
        assert ready.startswith(PREFIX)
        assert json.loads(ready[len(PREFIX):])['event'] == 'ready'
        process.stdin.close()
        assert process.wait(timeout=5) == 74
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        for stream in (process.stdin, process.stdout, process.stderr):
            stream.close()
