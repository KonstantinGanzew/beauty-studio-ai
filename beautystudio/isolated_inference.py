"""Supervise one cached inference process; native exits cannot kill the HTTP service."""
from collections import deque
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

from .engines import Cancelled
from .inference_worker import PREFIX
from .model_store import MODEL_DIR, ROOT

MAX_EVENT = 4 * 1024 * 1024


class WorkerExited(RuntimeError):
    def __init__(self, pid, device, code):
        self.pid, self.device, self.code = pid, device, code
        super().__init__(f'Процесс AI-обработки завершился неожиданно (код {code}).')


class IsolatedInference:
    def __init__(self, jobs, models=MODEL_DIR, device='auto', *, cancel_grace=1., worker_command=None):
        if device not in ('auto', 'cpu', 'dml') or not math.isfinite(cancel_grace) or cancel_grace < 0:
            raise ValueError('Invalid isolated inference configuration.')
        self.jobs, self.models = Path(jobs).resolve(), Path(models).resolve()
        self.requested_device = self.device = device
        self.cancel_grace = cancel_grace
        # Injection is for process-boundary tests only; never accepted from HTTP/options.
        self.worker_command = worker_command
        self.process = None
        self.events = None
        self.readers = []
        self.stderr_tail = deque(maxlen=32)
        self.recovered = False

    @staticmethod
    def _read_events(stream, events):
        try:
            while line := stream.readline(MAX_EVENT + 1):
                if len(line) > MAX_EVENT:
                    events.put({'event': 'protocol_error'})
                    return
                if not line.startswith(PREFIX):
                    continue
                try:
                    value = json.loads(line[len(PREFIX):])
                    if not isinstance(value, dict):
                        raise ValueError('Expected an event object.')
                except (ValueError, TypeError):
                    events.put({'event': 'protocol_error'})
                    return
                events.put(value)
        finally:
            events.put({'event': 'eof'})

    @staticmethod
    def _read_errors(stream, tail):
        for line in iter(lambda: stream.readline(8192), ''):
            tail.append(line.rstrip())

    def _start(self):
        command = (self.worker_command(self.device) if self.worker_command else
                   [sys.executable, '-m', 'beautystudio.inference_worker', '--jobs', str(self.jobs),
                    '--models', str(self.models), '--device', self.device])
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace',
                                   bufsize=1, close_fds=True,
                                   env={**os.environ, 'PYTHONUTF8': '1'},
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        self.process, self.events = process, queue.Queue()
        self.stderr_tail = deque(maxlen=32)
        self.readers = [threading.Thread(target=self._read_events, args=(process.stdout, self.events), daemon=True),
                        threading.Thread(target=self._read_errors, args=(process.stderr, self.stderr_tail), daemon=True)]
        for reader in self.readers:
            reader.start()

    def _send(self, message):
        self.process.stdin.write(json.dumps(message, ensure_ascii=True) + '\n')
        self.process.stdin.flush()

    def _stop(self, graceful=False):
        process = self.process
        if process is None:
            return
        try:
            if process.poll() is None and graceful:
                try:
                    self._send({'command': 'shutdown'})
                    process.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
        finally:
            for reader in self.readers:
                reader.join(timeout=1)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
            self.process, self.events, self.readers = None, None, []

    def _attempt(self, directory, options, cancel, progress):
        if cancel.is_set():
            raise Cancelled('Обработка отменена.')
        if self.process is None:
            self._start()
        process, events = self.process, self.events
        if process.poll() is not None:
            raise WorkerExited(process.pid, self.device, process.returncode)
        try:
            self._send({'command': 'run', 'id': directory.name, 'options': options.model_dump()})
        except (BrokenPipeError, OSError):
            # A broken pipe is not itself proof of a terminated process.
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError('Потеряно соединение с процессом AI-обработки.') from error
            raise WorkerExited(process.pid, self.device, process.returncode) from None
        cancellation_started = None
        while True:
            if cancel.is_set():
                if cancellation_started is None:
                    (directory / '.cancel-inference').touch(exist_ok=True)
                    cancellation_started = time.monotonic()
                if time.monotonic() - cancellation_started >= self.cancel_grace:
                    self._stop()
                    raise Cancelled('Обработка отменена.')
            try:
                event = events.get(timeout=.05)
            except queue.Empty:
                if process.poll() is not None:
                    if cancel.is_set():
                        raise Cancelled('Обработка отменена.')
                    raise WorkerExited(process.pid, self.device, process.returncode)
                continue
            kind = event.get('event')
            if kind == 'ready':
                if event.get('pid') != process.pid or event.get('device') != self.device:
                    raise RuntimeError('Некорректное подтверждение запуска AI-процесса.')
                continue
            if kind == 'eof':
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired as error:
                    raise RuntimeError('Процесс AI-обработки закрыл канал связи.') from error
                if cancel.is_set():
                    raise Cancelled('Обработка отменена.')
                raise WorkerExited(process.pid, self.device, process.returncode)
            if kind == 'protocol_error' or event.get('id') != directory.name:
                raise RuntimeError('Нарушен протокол процесса AI-обработки.')
            if kind == 'progress':
                value, message = event.get('value'), event.get('message')
                if (type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
                        or not isinstance(message, str)):
                    raise RuntimeError('Некорректный статус AI-обработки.')
                progress(value, message)
            elif kind == 'done' and isinstance(event.get('report'), dict):
                if cancel.is_set():
                    raise Cancelled('Обработка отменена.')
                return event['report'], process.pid
            elif kind == 'cancelled':
                raise Cancelled('Обработка отменена.')
            elif kind == 'error' and isinstance(event.get('message'), str):
                raise ValueError(event['message'])
            else:
                raise RuntimeError('Некорректный ответ процесса AI-обработки.')

    def run(self, directory, options, cancel, progress):
        directory = Path(directory)
        if directory.is_symlink() or directory.resolve(strict=True).parent != self.jobs:
            raise ValueError('Invalid isolated job directory.')
        attempts = []
        for _ in range(2):
            try:
                report, pid = self._attempt(directory, options, cancel, progress)
                attempts.append({'pid': pid, 'device': self.device, 'status': 'done'})
                report['inference_worker'] = {'isolated': True, 'requested_device': self.requested_device,
                                               'device': self.device, 'attempts': attempts}
                if self.recovered:
                    report.setdefault('warnings', []).append('После неожиданного завершения AI-процесса обработка выполняется на CPU. Для возврата к GPU перезапустите сервис.')
                temporary = directory / '.report-worker.tmp'
                temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
                temporary.replace(directory / 'report.json')
                return report
            except WorkerExited as error:
                attempts.append({'pid': error.pid, 'device': error.device, 'status': 'exited', 'exit_code': error.code})
                self._stop()
                if cancel.is_set():
                    raise Cancelled('Обработка отменена.') from None
                if self.device == 'cpu':
                    raise
                self.device, self.recovered = 'cpu', True
                progress(0., 'Процесс AI завершился. Повтор обработки на CPU.')
            except Cancelled:
                # Cooperative cancellation may leave a healthy cached worker.
                if self.process is not None and self.process.poll() is not None:
                    self._stop()
                raise
            except Exception:
                self._stop()
                raise
        raise RuntimeError('AI-обработка не завершена.')

    def close(self):
        self._stop(graceful=True)
