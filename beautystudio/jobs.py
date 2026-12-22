import json
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .engines import Cancelled, Engines
from .pipeline import RunOptions, run_pipeline

log = logging.getLogger(__name__)


@dataclass
class Job:
    id: str
    directory: Path
    state: str = "created"
    progress: float = 0
    message: str = "Ожидание снимка"
    report: dict | None = None
    cancel: threading.Event = field(default_factory=threading.Event)

    def public(self):
        return {"id": self.id, "directory": str(self.directory), "state": self.state,
                "progress": self.progress, "message": self.message, "report": self.report}


class JobManager:
    def __init__(self, directory: Path, engines: Engines, *, runner=None):
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.engines = engines
        self.runner = runner
        self.jobs: dict[str, Job] = {}
        self.lock = threading.RLock()
        # One supervisor owns the cached child. Inline engines remain injectable for unit tests.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="beauty-inference")

    def create(self) -> dict:
        with self.lock:
            if len(self.jobs) >= 100:
                raise ValueError("Лимит 100 заданий за сеанс. Удалите старые задания или перезапустите сервис.")
            job_id = uuid.uuid4().hex
            directory = self.directory / job_id
            directory.mkdir()
            job = Job(job_id, directory)
            self.jobs[job_id] = job
            return job.public()

    def get(self, job_id: str) -> Job:
        # Only IDs created by this process are accepted. No user supplied filesystem paths.
        with self.lock:
            if job_id not in self.jobs:
                raise KeyError("Задание не найдено в текущем сеансе сервиса.")
            return self.jobs[job_id]

    def snapshot(self, job_id: str) -> dict:
        with self.lock:
            return self.get(job_id).public()

    def submit(self, job_id: str, options: RunOptions) -> dict:
        with self.lock:
            job = self.get(job_id)
            if job.state != "created":
                raise ValueError("Это задание уже запускалось. Создайте новое для повторной обработки.")
            if any(j.state in ("queued", "running", "cancelling") for j in self.jobs.values()):
                raise ValueError("Уже выполняется обработка. Дождитесь её завершения.")
            if not (job.directory / "input.png").is_file():
                raise ValueError("Снимок ещё не экспортирован.")
            job.state = "queued"
            job.message = "В очереди"
            self.executor.submit(self._run, job, options)
            return job.public()

    def _run(self, job: Job, options: RunOptions):
        def progress(value: float, message: str):
            with self.lock:
                job.progress = value
                job.message = message

        with self.lock:
            job.state = "running"
        try:
            report = (self.runner.run(job.directory, options, job.cancel, progress) if self.runner else
                      run_pipeline(job.directory, options, self.engines, job.cancel, progress))
            with self.lock:
                if job.cancel.is_set():
                    raise Cancelled("Обработка отменена.")
                job.report = report
                if self.runner and 'heal_provider' in report:
                    self.engines.heal.provider = report['heal_provider']
                job.state = "done"
        except Cancelled:
            with self.lock:
                job.state = "cancelled"
                job.message = "Отменено. Результат не будет применён."
        except Exception as error:
            log.exception("Job %s failed", job.id)
            with self.lock:
                job.state = "error"
                job.message = str(error)
        finally:
            with self.lock:
                summary = job.public()
                (job.directory / "job.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
                )

    def cancel_job(self, job_id: str) -> dict:
        with self.lock:
            job = self.get(job_id)
            if job.state in ("created", "queued", "running", "cancelling"):
                job.cancel.set()
                job.state = "cancelled" if job.state == "created" else "cancelling"
                job.message = "Отмена после текущего участка"
            return job.public()

    def remove(self, job_id: str):
        import shutil

        with self.lock:
            job = self.get(job_id)
            if job.state in ("queued", "running", "cancelling"):
                raise ValueError("Сначала отмените задание и дождитесь завершения.")
            if job.directory.resolve().parent != self.directory.resolve():
                raise ValueError("Недопустимый каталог задания.")
            shutil.rmtree(job.directory)
            del self.jobs[job_id]

    def close(self):
        with self.lock:
            for job in self.jobs.values():
                job.cancel.set()
        self.executor.shutdown(wait=True, cancel_futures=True)
        try:
            if self.runner:
                self.runner.close()
        finally:
            self.engines.close()


def purge_old_jobs(directory: Path, days: int = 7) -> int:
    """Only our UUID job folders, never user-supplied paths or links."""
    import re
    import shutil

    removed = 0
    if not directory.exists():
        return removed
    for path in directory.iterdir():
        if (re.fullmatch(r"[0-9a-f]{32}", path.name) and path.is_dir()
                and not path.is_symlink() and path.resolve().parent == directory.resolve()
                and path.stat().st_mtime < time.time() - days * 86400):
            shutil.rmtree(path)
            removed += 1
    return removed
