"""Localhost QA. Write only decisions, timing and digests to stdout."""

import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import httpx

BASE = "http://127.0.0.1:8765"
AXES = ("generation", "manipulation")


def ready(image, text):
    return (
        image.get("mode") == "CURE_STRIDE"
        and image.get("ready") is True
        and set(image.get("selectedModels", [])) == set(AXES)
        and all(
            image.get("residentModels", {}).get(m) is True
            for m in ("CuRe", "C21", "TruFor", "F203")
        )
        and text.get("status") == "ready"
        and text.get("device") == "cpu"
    )


def image_test(client, path, route, seconds):
    data = path.read_bytes()
    row = {"sha256": hashlib.sha256(data).hexdigest(), "source": route, "ok": False}
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    end = datetime.now(timezone.utc) + timedelta(seconds=seconds)
    fields = {
        "analysisId": str(uuid4()),
        "elementId": str(uuid4()),
        "models": "ALL",
        "sourceType": route,
        "deadlineAt": end.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
    }
    row["requestId"] = str(uuid4())
    started = time.monotonic()
    try:
        r = client.post(
            "/internal/v1/image-analyses",
            headers={"X-Request-ID": row["requestId"]},
            data=fields,
            files={"file": ("qa" + path.suffix.lower(), data, mime)},
        )
        row["http"] = r.status_code
        r.raise_for_status()
        body = r.json()
        extra = body["recheck"]
        axes = extra["axes"]
        row["axes"] = axes
        row["policy"] = extra["policyHash"]
        row["primary"] = {
            k: {
                f: body[k].get(f)
                for f in ("modelName", "decision", "status", "modelVersion")
            }
            for k in AXES
        }
        row["ok"] = (
            body["status"] == "COMPLETED"
            and extra["policyHash"] == os.environ["DUNDEUNI_RECHECK_POLICY_SHA256"]
            and extra["requestId"] == row["requestId"]
            and extra["analysisId"] == fields["analysisId"]
            and extra["sourceType"] == route
            and all(
                body[k]["status"] == "SUCCEEDED"
                and axes[k]["finalDecision"] != "INCONCLUSIVE"
                for k in AXES
            )
        )
    except (httpx.HTTPError, KeyError, ValueError, TypeError) as exc:
        row["error"] = type(exc).__name__
    row["ms"] = round((time.monotonic() - started) * 1000)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=Path)
    parser.add_argument("--source", choices=["IMAGE", "SCREEN_CROP"], default="IMAGE")
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    parser.add_argument("--seconds", type=int, default=15)
    args = parser.parse_args()
    with httpx.Client(
        base_url=BASE, trust_env=False, timeout=max(35, args.seconds + 5)
    ) as client:
        if not ready(
            client.get("/healthz").raise_for_status().json(),
            client.get("http://127.0.0.1:8767/healthz").raise_for_status().json(),
        ):
            raise SystemExit("Check both /healthz responses")
        client.headers["Authorization"] = "Bearer " + os.environ["AI_SERVICE_TOKEN"]
        ok = True
        for expected, sample in [
            ("normal", "오늘 저녁 7시에 식당에서 만나자."),
            (
                "phishing",
                "[검찰청] 계좌가 범죄에 연루되었습니다. 안전계좌로 즉시 송금하세요.",
            ),
        ]:
            start = time.monotonic()
            result = (
                client.post(
                    "/internal/v1/text-analyses",
                    headers={"X-Request-ID": str(uuid4())},
                    json={"text": sample},
                )
                .raise_for_status()
                .json()
            )
            print(
                json.dumps(
                    {
                        "sample": expected,
                        "decision": result["decision"],
                        "ms": round((time.monotonic() - start) * 1000),
                    }
                )
            )
            ok &= result["status"] == "COMPLETED" and result["decision"] == expected
        if args.images:
            paths = sorted(
                p
                for p in args.images.iterdir()
                if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
            )
            if not paths:
                parser.error("No JPEG or PNG files")
            with ThreadPoolExecutor(args.workers) as pool:
                for row in pool.map(
                    lambda p: image_test(client, p, args.source, args.seconds), paths
                ):
                    print(json.dumps(row), flush=True)
                    ok &= row["ok"]
        if not ok:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
