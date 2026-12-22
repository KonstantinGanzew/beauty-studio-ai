"""Lightweight child fixture: real OS exits, delays and protocol messages; no AI claims."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

PREFIX = 'BEAUTY_WORKER_EVENT '
parser = argparse.ArgumentParser()
parser.add_argument('--jobs', type=Path, required=True)
parser.add_argument('--device', required=True)
parser.add_argument('--behavior', required=True)
args = parser.parse_args()
with (args.jobs / 'starts.jsonl').open('a', encoding='utf-8') as stream:
    stream.write(json.dumps({'pid': os.getpid(), 'device': args.device}) + '\n')


def emit(event, **payload):
    print(PREFIX + json.dumps({'event': event, **payload}), flush=True)


emit('ready', pid=os.getpid(), device=args.device)
for line in sys.stdin:
    command = json.loads(line)
    if command == {'command': 'shutdown'}:
        break
    identifier = command['id']
    directory = args.jobs / identifier
    if args.behavior.startswith('crash-auto') and args.device != 'cpu':
        (directory / 'result.png').write_bytes(b'incomplete GPU output')
        os._exit(37)
    if args.behavior == 'crash-both':
        os._exit(38)
    if args.behavior == 'error':
        emit('error', id=identifier, message='Fixture validation error')
        continue
    if args.behavior == 'wrong-id':
        emit('done', id='wrong-id', report={})
        continue
    emit('progress', id=identifier, value=.5, message='Fixture processing')
    if args.behavior == 'hang':
        while True:
            time.sleep(.05)
    if args.behavior == 'cooperative':
        while not (directory / '.cancel-inference').exists():
            time.sleep(.01)
        emit('cancelled', id=identifier)
        continue
    if args.behavior == 'crash-auto-hold-cpu':
        while not (directory / 'continue-fixture').exists():
            time.sleep(.01)
    if args.behavior == 'stderr':
        sys.stderr.write('fixture diagnostics\n' * 10000)
        sys.stderr.flush()
    shutil.copyfile(directory / 'input.png', directory / 'result.png')
    report = {'module': command['options']['module'], 'heal_provider': args.device,
              'warnings': [], 'worker_fixture': True}
    (directory / 'report.json').write_text(json.dumps(report), encoding='utf-8')
    emit('done', id=identifier, report=report)
