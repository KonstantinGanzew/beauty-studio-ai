"""Windows real-model HTTP/process validation; does not grade portrait retouch quality."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageCms

from beautystudio.imaging import load_rgb, save_rgb
from beautystudio.model_store import ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OwnedProcess:
    """Keep the handle for the reported private child, avoiding PID reuse on termination."""
    def __init__(self, pid):
        kernel = self.kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.QueryFullProcessImageNameW.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                                     ctypes.c_wchar_p, ctypes.POINTER(ctypes.c_uint32)]
        kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
        kernel.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        self.handle = kernel.OpenProcess(0x100000 | 0x1000 | 1, False, pid)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        buffer, size = ctypes.create_unicode_buffer(32768), ctypes.c_uint32(32768)
        if not kernel.QueryFullProcessImageNameW(self.handle, 0, buffer, ctypes.byref(size)):
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())
        if Path(buffer.value).resolve() != Path(sys.executable).resolve():
            self.close()
            raise AssertionError('The private worker executable does not match.')

    def code(self):
        code = ctypes.c_uint32()
        if not self.kernel.GetExitCodeProcess(self.handle, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        return code.value

    def terminate_for_test(self):
        assert self.code() == 259, 'Owned worker was already stopped.'
        if not self.kernel.TerminateProcess(self.handle, 91):
            raise ctypes.WinError(ctypes.get_last_error())
        assert self.kernel.WaitForSingleObject(self.handle, 10000) == 0
        assert self.code() == 91

    def close(self):
        if self.handle:
            self.kernel.CloseHandle(self.handle)
            self.handle = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--portrait', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.name != 'nt':
        raise SystemExit('This process-lifecycle probe requires Windows.')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    portrait_hash = digest(args.portrait)
    home = output / 'service'
    environment = {**os.environ, 'BEAUTY_STUDIO_DATA': str(home), 'PYTHONUTF8': '1'}
    connection, child_handles, records = None, [], []

    def request(route, method='GET', payload=None, content_type='application/json', raw=False):
        headers = {'Authorization': 'Bearer ' + connection['token'], 'Content-Type': content_type}
        with urlopen(Request(f'http://127.0.0.1:{connection["port"]}' + route,
                             data=payload, method=method, headers=headers), timeout=5) as response:
            return response.read() if raw else json.load(response)

    def run(label, source, options, selection=None):
        started = time.monotonic()
        job = request('/v1/jobs', 'POST', b'{}')
        identifier = job['id']
        assert Path(job['directory']).resolve().parent == (home / 'jobs').resolve()
        request(f'/v1/jobs/{identifier}/upload/input', 'PUT', source.read_bytes(), 'image/png')
        if selection:
            request(f'/v1/jobs/{identifier}/upload/selection', 'PUT', selection.read_bytes(), 'image/png')
        request(f'/v1/jobs/{identifier}/run', 'POST', json.dumps(options).encode())
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            state = request(f'/v1/jobs/{identifier}')
            if state['state'] in ('done', 'error', 'cancelled'):
                break
            assert process.poll() is None
            time.sleep(.1)
        else:
            raise AssertionError('Observation deadline expired; cleanup will stop this private service.')
        assert state['state'] == 'done', state['message']
        report = request(f'/v1/jobs/{identifier}/files/report.json')
        assert report == state['report'] and report['inference_worker']['isolated']
        assert report['inference_worker']['attempts'][-1]['pid'] != process.pid
        directory = output / label
        directory.mkdir()
        for name in ('report.json', 'result.png', 'effect.png', 'mask.png'):
            (directory / name).write_bytes(request(f'/v1/jobs/{identifier}/files/{name}', raw=True))
        value = {'label': label, 'id': identifier, 'wall_seconds': time.monotonic() - started,
                 'input_sha256': digest(source), 'inference_worker': report['inference_worker'],
                 'heal_provider': report['heal_provider'],
                 'artifacts': {p.name: digest(p) for p in directory.iterdir()}}
        records.append(value)
        print(json.dumps({'completed': label, 'seconds': value['wall_seconds'],
                          'device': report['inference_worker']['device']}), flush=True)
        return report, directory, value

    flags = subprocess.CREATE_NO_WINDOW
    with (output / 'service.log').open('xb') as log:
        process = subprocess.Popen([sys.executable, '-m', 'beautystudio', 'serve', '--device', 'auto'],
                                   cwd=ROOT, env=environment, stdout=log, stderr=log, creationflags=flags)
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                assert process.poll() is None
                try:
                    connection = json.loads((home / 'connection.json').read_text(encoding='utf-8'))
                    health = request('/v1/health')
                    break
                except (OSError, URLError):
                    time.sleep(.05)
            else:
                raise AssertionError('Private service did not become ready.')
            assert connection['pid'] == process.pid and health['inference_isolated']
            first, directory, record = run('skin-auto', args.portrait, {'module': 'skin_mask'})
            mask = np.array(Image.open(directory / 'mask.png'))
            record['mask_nonzero'] = int(np.count_nonzero(mask))
            assert record['mask_nonzero'] > 0
            pid = first['inference_worker']['attempts'][-1]['pid']
            original_worker = OwnedProcess(pid)
            child_handles.append(original_worker)
            source = np.full((160, 180, 3), [170, 140, 120], np.uint8)
            source[75:85, 85:95] = [200, 20, 40]
            selection = np.zeros(source.shape[:2], np.uint8)
            selection[72:88, 82:98] = 255
            Image.fromarray(selection).save(output / 'selection.png')
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            options = {'module': 'heal', 'skin_only': False, 'protect_features': False,
                       'feather': 0, 'strength': 1}
            for label, bits in (('heal-auto', 8), ('heal-recovered-cpu', 8), ('heal-cpu-rgb16', 16)):
                pixels = source if bits == 8 else source.astype(np.uint16) * 257 + 7
                input_path = output / (label + '-input.png')
                save_rgb(input_path, pixels, profile)
                before_hash = digest(input_path)
                report, directory, record = run(label, input_path, options, output / 'selection.png')
                result, result_profile = load_rgb(directory / 'result.png')
                assert result.dtype == pixels.dtype and result_profile == profile
                assert np.array_equal(result[selection == 0], pixels[selection == 0])
                target = np.array([170, 140, 120], float) * (257 if bits == 16 else 1) + (7 if bits == 16 else 0)
                before = float(np.abs(pixels[75:85, 85:95].astype(float) - target).mean())
                after = float(np.abs(result[75:85, 85:95].astype(float) - target).mean())
                assert after < before and before_hash == digest(input_path)
                record.update(bits=bits, before_mae=before, after_mae=after,
                              outside_max_error=0, icc_exact=True)
                attempts = report['inference_worker']['attempts']
                if label == 'heal-auto':
                    assert attempts == [{'pid': pid, 'device': 'auto', 'status': 'done'}]
                    assert report['heal_provider'] == 'DmlExecutionProvider+CPUExecutionProvider'
                    original_worker.terminate_for_test()
                    assert request('/v1/health')['inference_isolated'] and process.poll() is None
                elif label == 'heal-recovered-cpu':
                    assert len(attempts) == 2 and attempts[0]['exit_code'] == 91
                    assert attempts[0]['pid'] == pid and attempts[-1]['device'] == 'cpu'
                    assert report['heal_provider'] == 'CPUExecutionProvider' and report['warnings']
                    cpu_pid = attempts[-1]['pid']
                    child_handles.append(OwnedProcess(cpu_pid))
                else:
                    assert attempts == [{'pid': cpu_pid, 'device': 'cpu', 'status': 'done'}]
                    assert report['heal_provider'] == 'CPUExecutionProvider'
            final_health = request('/v1/health')
            request('/v1/shutdown', 'POST', b'{}')
            assert process.wait(timeout=20) == 0
            assert not (home / 'connection.json').exists()
            assert [handle.code() for handle in child_handles] == [91, 0]
            assert digest(args.portrait) == portrait_hash
            summary = {'version': health['version'], 'service_pid': process.pid,
                       'controlled_child_termination_code': 91, 'native_crash_reproduced': False,
                       'records': records, 'final_health': final_health,
                       'child_exit_codes': [handle.code() for handle in child_handles],
                       'service_exit_code': process.returncode, 'portrait_sha256': portrait_hash,
                       'quality_scope': 'Technical runtime checks; synthetic Heal, no Beauty quality claim.',
                       'photoshop_processing': False}
            (output / 'report.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
            print(json.dumps({'report': str(output / 'report.json'), 'passed': True}), flush=True)
        finally:
            if process.poll() is None:
                try:
                    request('/v1/shutdown', 'POST', b'{}')
                    process.wait(timeout=20)
                except (OSError, URLError, subprocess.TimeoutExpired):
                    process.kill()
                    process.wait(timeout=10)
            for handle in child_handles:
                handle.close()


if __name__ == '__main__':
    main()
