"""Private persistent inference child. Never used as an HTTP or user-command endpoint."""
import argparse
import json
import os
from pathlib import Path
import queue
import re
import sys
import threading
import time
import traceback

PREFIX = 'BEAUTY_WORKER_EVENT '
MAX_COMMAND = 65536


def command_reader(commands):
    pending = b''
    descriptor = sys.stdin.fileno()
    if os.name == 'nt':
        # A blocking CRT _read on stdin can stall native-library initialization.
        # Peek the anonymous pipe first; only read bytes already available.
        import ctypes
        import msvcrt
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        peek = kernel.PeekNamedPipe
        peek.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p,
                         ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
        peek.restype = ctypes.c_int
        handle = msvcrt.get_osfhandle(descriptor)
    while True:
        count = 8192
        if os.name == 'nt':
            available = ctypes.c_uint32()
            if not peek(handle, None, 0, None, ctypes.byref(available), None):
                os._exit(74 if ctypes.get_last_error() == 109 else 75)
            if not available.value:
                time.sleep(.02)
                continue
            count = min(count, available.value)
        chunk = os.read(descriptor, count)
        if not chunk:
            # The only writer belongs to the service. Observe loss of its pipe
            # independently of cooperative pipeline checkpoints.
            os._exit(74)
        pending += chunk
        while b'\n' in pending:
            line, pending = pending.split(b'\n', 1)
            if len(line) > MAX_COMMAND:
                os._exit(75)
            try:
                commands.put(json.loads(line))
            except (ValueError, UnicodeError):
                os._exit(75)
        if len(pending) > MAX_COMMAND:
            os._exit(75)


class FileCancellation:
    def __init__(self, path):
        self.path = path

    def is_set(self):
        return self.path.exists()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--device', choices=('auto', 'cpu', 'dml'), required=True)
    args = parser.parse_args()
    root = args.jobs.resolve(strict=True)
    wire = sys.stdout
    sys.stdout = sys.stderr

    def emit(event, **payload):
        wire.write(PREFIX + json.dumps({'event': event, **payload}, ensure_ascii=True) + '\n')
        wire.flush()

    commands = queue.Queue(maxsize=2)
    threading.Thread(target=command_reader, args=(commands,), daemon=True, name='service-pipe').start()
    # Import native processing only in the child, after the parent-loss watcher starts.
    from .engines import Cancelled, Engines
    from .pipeline import RunOptions, run_pipeline
    engines = Engines(args.models, args.device)
    emit('ready', pid=os.getpid(), device=args.device)
    while True:
        command = commands.get()
        if command == {'command': 'shutdown'}:
            engines.close()
            os._exit(0)
        identifier = command.get('id') if isinstance(command, dict) else None
        try:
            if (not isinstance(command, dict) or set(command) != {'command', 'id', 'options'}
                    or command['command'] != 'run' or not isinstance(identifier, str)
                    or not re.fullmatch('[0-9a-f]{32}', identifier)):
                raise ValueError('Invalid private worker command.')
            directory = root / identifier
            if directory.is_symlink() or directory.resolve(strict=True).parent != root or not directory.is_dir():
                raise ValueError('Invalid private job directory.')
            options = RunOptions.model_validate(command['options'])
            report = run_pipeline(directory, options, engines, FileCancellation(directory / '.cancel-inference'),
                                  lambda value, message: emit('progress', id=identifier, value=value, message=message))
            emit('done', id=identifier, report=report)
        except Cancelled:
            emit('cancelled', id=identifier)
        except Exception as error:
            traceback.print_exc(file=sys.stderr)
            emit('error', id=identifier, message=str(error))


if __name__ == '__main__':
    main()
