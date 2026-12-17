import asyncio
import sys

import pytest
from conftest import request_headers, request_parts
from PIL import Image
from starlette.testclient import TestClient

from image_analysis.adapters import MockAdapter
from image_analysis.app import ENDPOINT, create_app
from image_analysis.config import Settings
from image_analysis.cure import CureAdapter
from image_analysis.recheck import VERSIONS, LocalScorer
from image_analysis.resident import Resident, Worker


@pytest.mark.parametrize("shutdown", [False, True])
def test_f203_recovery_after_timeout(monkeypatch, tmp_path, shutdown):
    async def run():
        resident = Resident(LocalScorer(None, tmp_path), object.__new__(CureAdapter))
        old = Worker("F203")
        resident.workers["F203"] = old
        old.process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import time; time.sleep(30)",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        warming = asyncio.Event()
        ready = asyncio.Event()
        replacements = []

        async def start(worker, *args):
            replacements.append(worker)
            worker.process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                "import json,sys; h=json.loads(input()); "
                "print(json.dumps([h[0],0.8]),flush=True); sys.stdin.read()",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
            )
            worker.warm_ms = 1000
            warming.set()
            await ready.wait()

        monkeypatch.setattr(Worker, "start", start)
        resident._monitor = asyncio.create_task(resident._watch_f203(tmp_path))
        try:
            with Image.new("RGB", (1, 1)) as image:
                with pytest.raises(asyncio.TimeoutError):
                    await asyncio.wait_for(resident("F203", image), 0.1)
                await asyncio.wait_for(warming.wait(), 8)
                assert not resident.available("F203")
                if not shutdown:
                    ready.set()
                    await asyncio.sleep(0)
                    assert resident.available("F203")
                    assert resident.minimum_f203_ms == 1250
                    assert await resident("F203", image) == 0.8
        finally:
            await resident.close()
        assert len(replacements) == 1
        assert replacements[0].process is None
        assert resident._monitor is None

    asyncio.run(run())


def test_lifetime_and_warm_admission(monkeypatch, tmp_path):
    monkeypatch.setenv("DUNDEUNI_RECHECK", "1")
    monkeypatch.setenv("DUNDEUNI_FORENSICS_LAB", str(tmp_path))
    monkeypatch.setenv("DUNDEUNI_TRUFOR_ROOT", str(tmp_path))
    monkeypatch.delenv("DUNDEUNI_PRELOAD", raising=False)
    cure = object.__new__(CureAdapter)
    cure.root = cure.python = cure.probe_checkpoint = tmp_path
    cure.ready = True
    cure.model_version = "probe"
    stride = MockAdapter("manipulation", value=0.1)
    stride.model_name = "STRIDE"

    class Tru:
        model_version = VERSIONS["TruFor"]
        python = tmp_path

        def matches_recheck(self, expected):
            return self.model_version == expected

        def __init__(self, root):
            self.root = root

    monkeypatch.setattr("image_analysis.resident.TruForAdapter", Tru)
    starts, stops, calls = [], [], []

    async def start(self, *args):
        starts.append(self.name)
        self.warm_ms = 30

    async def stop(self, force=False):
        stops.append(self.name)

    async def score(self, image):
        calls.append(self.name)
        return 0.9 if self.name == "F203" else 0.1

    monkeypatch.setattr(
        "image_analysis.resident.Resident.available", lambda self, name: True
    )
    monkeypatch.setattr(Worker, "start", start)
    monkeypatch.setattr(Worker, "close", stop)
    monkeypatch.setattr(Worker, "score", score)
    settings = Settings(
        mode="CURE_STRIDE",
        probe_cure=True,
        generation_hold_low=0.5,
        generation_hold_high=0.5,
    )
    app = create_app(settings, adapters=dict(generation=cure, manipulation=stride))
    service = app.state.service
    rules = {
        k: dict(
            version=v,
            threshold=0.5,
            validationId="mock",
            coldBudgetMs=41000,
            warmBudgetMs=250,
        )
        for k, v in VERSIONS.items()
    }
    service.cascade.profiles = {"IMAGE": rules}
    with TestClient(app, client=("127.0.0.1", 5050)) as client:
        assert starts == ["CuRe", "TruFor", "C21", "F203"]
        for expected in ["WARNING", "WARNING", "NO_BUDGET"]:
            if expected == "NO_BUDGET":
                service.resident.minimum_f203_ms = 60000
            res = client.post(
                ENDPOINT, headers=request_headers(), files=request_parts()
            )
            assert res.status_code == 200, res.text
            axes = res.json()["recheck"]["axes"]
            assert axes["manipulation"]["stages"][-1]["status"] == expected
        assert calls.count("F203") == 2  # third request lacked budget
        assert calls.count("CuRe") == calls.count("TruFor") == calls.count("C21") == 3
        service.resident.trufor_max_pixels = 64 * 48 - 1
        guarded = client.post(
            ENDPOINT, headers=request_headers(), files=request_parts()
        )
        axes = guarded.json()["recheck"]["axes"]
        assert axes["manipulation"]["stages"][0]["status"] == "MEMORY_GUARD"
        assert axes["manipulation"]["stages"][1]["status"] == "SKIPPED"
        assert axes["generation"]["stages"][0]["status"] == "CLEAR"
        service.resident.trufor_max_pixels = 2_200_000
        service.resident.available = lambda name: name != "TruFor"
        body = client.post(
            ENDPOINT, headers=request_headers(), files=request_parts()
        ).json()
        axes = body["recheck"]["axes"]
        assert axes["manipulation"]["stages"][0]["status"] == "RUNTIME_UNAVAILABLE"
        assert axes["generation"]["stages"][0]["status"] == "CLEAR"
        service.resident.available = lambda name: name != "CuRe"
        res = client.post(ENDPOINT, headers=request_headers(), files=request_parts())
        assert res.json()["generation"]["errorCode"] == "MODEL_RUNTIME_UNAVAILABLE"
        assert res.json()["manipulation"]["status"] == "SUCCEEDED"
    assert stops == starts and len(starts) == 4
    stride.gpu_bytes = lambda: 11 * 1024**3
    parked = []
    stride.park_backbone = lambda: parked.append(True)
    monkeypatch.setenv("DUNDEUNI_MASKCLIP_CUDA", "1")
    monkeypatch.setenv("DUNDEUNI_TRUFOR_LOW_MEMORY", "0")
    with TestClient(app):
        assert service.resident.trufor_max_pixels == 1_000_000
    monkeypatch.setenv("DUNDEUNI_TRUFOR_LOW_MEMORY", "1")
    with TestClient(app, client=("127.0.0.1", 5050)) as client:
        from conftest import image_bytes

        for size, expected in [
            ((1000, 1000), "CLEAR"),
            ((1200, 1553), "CLEAR"),
            ((1200, 2000), "MEMORY_GUARD"),
        ]:
            response = client.post(
                ENDPOINT,
                headers=request_headers(),
                files=request_parts(image_bytes(size=size)),
            )
            axis = response.json()["recheck"]["axes"]["manipulation"]
            assert axis["stages"][0]["status"] == expected
        assert parked == [True]
    assert isinstance(service.cascade.score, LocalScorer)
    monkeypatch.setenv("DUNDEUNI_PRELOAD", "0")
    with TestClient(app):
        assert service.resident is None


@pytest.mark.parametrize("mode", ["normal", "mismatch", "timeout", "error"])
def test_worker_framing_and_cleanup(mode):
    async def run():
        worker = Worker("test")
        script = """
import json,sys,time
for line in sys.stdin.buffer:
    token,w,h,fmt=json.loads(line)
    data=sys.stdin.buffer.read(w*h*3)
    if sys.argv[1]=='timeout':time.sleep(5)
    if sys.argv[1]=='error' and data[0]:
        print(json.dumps([token,None]),flush=True)
        continue
    if sys.argv[1]=='mismatch':token='old'
    print(json.dumps([token,data[0]/255]),flush=True)
"""
        p = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            script,
            mode,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        worker.process = p
        try:
            with Image.new("RGB", (5, 5), "red") as image:
                if mode == "error":
                    with pytest.raises(RuntimeError):
                        await worker.score(image)
                    image.paste("black", (0, 0, 5, 5))
                    assert await worker.score(image) == 0
                elif mode == "normal":
                    assert await worker.score(image) == 1
                    image.paste("black", (0, 0, 5, 5))
                    assert await worker.score(image) == 0
                    assert worker.process is p
                else:
                    with pytest.raises(
                        asyncio.TimeoutError if mode == "timeout" else ValueError
                    ):
                        await asyncio.wait_for(
                            worker.score(image), 0.1 if mode == "timeout" else 3
                        )
                    assert worker.process is None
        finally:
            await worker.close()
        assert p.returncode is not None

    asyncio.run(run())


@pytest.mark.parametrize(
    "height,width", [(1808, 1200), (1553, 1200), (506, 4096), (4096, 510)]
)
def test_noiseprint_strips_preserve_neighbors_and_cover_input(height, width):
    from image_analysis.resident_worker import stripe_ranges

    cursor = 0
    for lo, hi, start, end in stripe_ranges(height, width):
        assert start == cursor and start < end
        assert lo == max(0, start - 17)
        assert hi == min(height, end + 17)
        assert (hi - lo) * width <= 360000
        cursor = end
    assert cursor == height
