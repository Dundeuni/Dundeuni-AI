"""Server-lifetime workers. No cold fallback inside a request."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

from PIL import Image

from image_analysis.cure import CureAdapter
from image_analysis.recheck import VERSIONS, LocalScorer
from image_analysis.trufor import TruForAdapter


class InferenceFailed(RuntimeError):
    """A framed error does not poison subsequent requests."""


class Worker:
    def __init__(self, name: str) -> None:
        self.name = name
        self.process: asyncio.subprocess.Process | None = None
        self.lock = asyncio.Lock()
        self.warm_ms = 0

    async def reply(self, token: str) -> float:
        p = self.process
        if not p or not p.stdout:
            raise RuntimeError("Worker not running")
        key, value = json.loads(await p.stdout.readline())
        if key == token and value is None:
            raise InferenceFailed(self.name)
        if key != token or type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("Invalid worker reply")
        return float(value)

    async def start(self, python: Path, root: Path, probe: str = "") -> None:
        env = dict(
            os.environ,
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            NO_ALBUMENTATIONS_UPDATE="1",
            OMP_NUM_THREADS="4",
        )
        env.pop("DUNDEUNI_AI_SERVICE_TOKEN", None)
        self.process = await asyncio.create_subprocess_exec(
            str(python),
            "-I",
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).with_name("resident_worker.py")),
            self.name,
            str(root.resolve()),
            probe,
            env=env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        seconds = await asyncio.wait_for(self.reply(self.name), 180)
        self.warm_ms = math.ceil(seconds * 1000)

    async def score(self, image: Image.Image) -> float:
        async with self.lock:
            p = self.process
            if not p or not p.stdin or p.returncode is not None:
                raise RuntimeError("Unavailable worker")
            token = uuid4().hex
            if image.mode != "RGB":
                raise ValueError("Expected normalized RGB")
            header = [token, *image.size, image.info.get("analysis_source_format")]
            try:
                p.stdin.write((json.dumps(header) + "\n").encode())
                p.stdin.write(image.tobytes())
                await p.stdin.drain()
                value = await self.reply(token)
                if not 0 <= value <= 1:
                    raise ValueError("Invalid probability")
                return value
            except InferenceFailed:
                raise
            except BaseException as exc:
                logging.getLogger(__name__).warning(
                    "Stopping %s worker pid=%s reason=%s exit=%s",
                    self.name,
                    p.pid,
                    type(exc).__name__,
                    p.returncode,
                )
                await self.close(force=True)
                raise

    async def close(self, force: bool = False) -> None:
        p, self.process = self.process, None
        if p is None or p.returncode is not None:
            return
        if not force and p.stdin:
            p.stdin.close()
            try:
                await asyncio.wait_for(p.wait(), 5)
                return
            except asyncio.TimeoutError:
                pass
        if os.name == "nt":
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/PID",
                str(p.pid),
                "/T",
                "/F",
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        if p.returncode is None:
            try:
                p.kill()
            except ProcessLookupError:
                pass
        await p.wait()


class Resident:
    resident = True

    def __init__(self, local: LocalScorer, cure: CureAdapter) -> None:
        self.local = local
        self.cure = cure
        self.workers: dict[str, Worker] = {}
        self._monitor: asyncio.Task[None] | None = None
        self.minimum_f203_ms = 41000
        self.trufor_max_pixels = 2_200_000
        self.park: Callable[[], None] | None = None

    async def start(self) -> None:
        lab = self.local.lab
        for name in ("CuRe", "TruFor", "C21", "F203"):
            worker = Worker(name)
            self.workers[name] = worker
            try:
                if name == "CuRe":
                    if not self.cure.probe_checkpoint:
                        raise ValueError("Missing probe")
                    await worker.start(
                        self.cure.python,
                        self.cure.root,
                        str(self.cure.probe_checkpoint),
                    )
                elif name == "TruFor":
                    if not self.local.root:
                        raise ValueError("Missing TruFor")
                    adapter = TruForAdapter(self.local.root)
                    if adapter.model_version != VERSIONS[name]:
                        raise ValueError("Unexpected TruFor")
                    await worker.start(adapter.python, adapter.root)
                else:
                    if not lab:
                        raise ValueError("Missing lab")
                    await worker.start(lab / ".venv/Scripts/python.exe", lab)
                if name == "F203":
                    self.minimum_f203_ms = math.ceil(worker.warm_ms * 1.15) + 100
                    if worker.process and lab:
                        self._monitor = asyncio.create_task(self._watch_f203(lab))
                logging.getLogger(__name__).info(
                    "Ready %s warm_ms=%d", name, worker.warm_ms
                )
            except Exception:
                logging.getLogger(__name__).exception("Preload failed for %s", name)
                await worker.close(force=True)

    async def _watch_f203(self, lab: Path) -> None:
        # Never reuse a timed-out stream or retry an image past its deadline.
        log = logging.getLogger(__name__)
        while True:
            old = self.workers["F203"]
            process = old.process
            if process is not None:
                code = await process.wait()
                log.warning("F203 worker exited pid=%s code=%s", process.pid, code)
            async with old.lock:
                await old.close(force=True)
            for delay in (2, 10, 30):
                await asyncio.sleep(delay)
                candidate = Worker("F203")
                try:
                    await candidate.start(lab / ".venv/Scripts/python.exe", lab)
                    if (
                        not candidate.process
                        or candidate.process.returncode is not None
                    ):
                        raise RuntimeError("F203 exited during warmup")
                except asyncio.CancelledError:
                    await candidate.close(force=True)
                    raise
                except Exception:
                    log.exception("F203 recovery failed")
                    await candidate.close(force=True)
                    continue
                self.minimum_f203_ms = math.ceil(candidate.warm_ms * 1.15) + 100
                self.workers["F203"] = candidate
                log.info("Recovered F203 warm_ms=%d", candidate.warm_ms)
                break
            else:
                log.error("F203 recovery exhausted after 3 attempts")
                return

    def available(self, name: str) -> bool:
        worker = self.workers.get(name)
        return bool(worker and worker.process and worker.process.returncode is None)

    async def __call__(self, name: str, image: Image.Image) -> float:
        if name == "TruFor" and self.park and image.width * image.height > 1_000_000:
            self.park()
        return await self.workers[name].score(image)

    async def close(self) -> None:
        if self._monitor is not None:
            self._monitor.cancel()
            await asyncio.gather(self._monitor, return_exceptions=True)
            self._monitor = None
        await asyncio.gather(*(worker.close() for worker in self.workers.values()))
