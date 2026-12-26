"""Single-workstation service. Uploads are processed in memory, one at a time."""

import asyncio
import gc
import json
from pathlib import Path

import torch
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from ribmapx import __version__
from ribmapx.pipeline.registry import runtime_home

from .imaging import MAX_UPLOAD, InvalidFilm, decode, presentation, sample_bytes
from .inference import Pipeline
from .pacs import Archive

STATIC = Path(__file__).with_name("static")


def default_sample_path() -> Path:
    home = runtime_home()
    path = home / "data/viewer/chest-pa.png"
    if (home / "DEPLOYMENT_MANIFEST.json").is_file() and not path.is_file():
        return Path.home() / ".cache/ribmapx/chest-pa.png"
    return path


SAMPLE_PATH = default_sample_path()


class LocalOnly:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        request = Request(scope)
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers['host']}":
            return await Response(status_code=403)(scope, receive, send)

        async def secure(message: dict) -> None:
            if message["type"] == "http.response.start":
                message["headers"].extend(
                    [
                        (b"cache-control", b"no-store"),
                        (b"x-content-type-options", b"nosniff"),
                        (b"referrer-policy", b"no-referrer"),
                        (b"cross-origin-resource-policy", b"same-origin"),
                        (
                            b"content-security-policy",
                            b"default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
                        ),
                    ]
                )
            await send(message)

        await self.app(scope, receive, secure)


def create_app(
    pipeline: Pipeline,
    sample_path: Path | None = None,
    *,
    archive: Archive | None = None,
) -> Starlette:
    sample = sample_bytes(sample_path or default_sample_path())
    # Only the public, checksum-verified sample is cacheable.
    example: Response | None = None
    busy = asyncio.Lock()

    async def health(request: Request) -> Response:
        return JSONResponse(
            {
                "status": "ok",
                "version": __version__,
                "segmentation_ready": pipeline.model is not None,
                "detection_ready": pipeline.det_model is not None,
                "device": pipeline.device,
                "detector_device": pipeline.detector_device,
            }
        )

    async def status(request: Request) -> Response:
        return JSONResponse(
            {
                "version": __version__,
                "sample": sample is not None,
                "pacs": archive is not None,
                "segmentation": pipeline.segmentation,
                "detector": pipeline.detector_sha,
                "detection_model": pipeline.detection_model,
                "detector_info": pipeline.detector_info,
                "device": pipeline.device,
                "detector_device": pipeline.detector_device,
                "max_bytes": MAX_UPLOAD,
            }
        )

    def process(data: bytes, is_sample: bool, reference: bool = False) -> Response:
        try:
            film = decode(data)
            if reference:
                return JSONResponse(presentation(film))
            result = pipeline.analyze(film, sample=is_sample)
            states = {result.get("segmentation"), result.get("detection")}
            if "failed" in states and "ok" not in states:
                codes = {result.get("seg_error_code"), result.get("det_error_code")}
                oom = bool(codes & {"cuda_oom", "out_of_memory"})
                return JSONResponse(
                    {
                        "error": "Không đủ bộ nhớ để phân tích phim. Hãy thử ảnh nhỏ hơn hoặc chuyển sang CPU."
                        if oom
                        else "Phân tích AI thất bại. Kiểm tra mô hình và thử lại.",
                        **{
                            key: result.get(key)
                            for key in (
                                "segmentation",
                                "detection",
                                "seg_error_code",
                                "det_error_code",
                            )
                        },
                    },
                    status_code=503 if oom or "gpu_error" in codes else 500,
                )
            return JSONResponse(result)
        except InvalidFilm as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        except (MemoryError, torch.cuda.OutOfMemoryError):
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return JSONResponse(
                {
                    "error": "Không đủ bộ nhớ để xử lý phim. Hãy thử ảnh nhỏ hơn hoặc chuyển sang CPU."
                },
                status_code=503,
            )
        except Exception:  # noqa: BLE001 - patient-free boundary around native codecs
            return JSONResponse(
                {"error": "Không thể xử lý phim. Kiểm tra cấu hình và thử lại."},
                status_code=500,
            )

    async def demo(request: Request) -> Response:
        nonlocal example
        if not sample:
            return JSONResponse({"error": "Chưa có phim mẫu."}, status_code=404)
        async with busy:
            if example is None:
                response = await run_in_threadpool(process, sample, True)
                if response.status_code != 200:
                    return response
                example = response
            return example

    async def analyze(request: Request) -> Response:
        if request.headers.get("content-type") != "application/octet-stream":
            return JSONResponse({"error": "Vui lòng mở một tệp ảnh."}, status_code=415)
        size = request.headers.get("content-length", "")
        too_large = JSONResponse({"error": "Chọn tệp tối đa 32 MB."}, status_code=413)
        if size and (not size.isdecimal() or len(size) > 10 or int(size) > MAX_UPLOAD):
            return too_large
        if busy.locked():
            return JSONResponse(
                {"error": "Máy đang xử lý phim. Thử lại sau ít giây."}, status_code=429
            )
        async with busy:
            payload = bytearray()
            async for chunk in request.stream():
                if len(payload) + len(chunk) > MAX_UPLOAD:
                    return too_large
                payload.extend(chunk)
            return await run_in_threadpool(
                process, bytes(payload), False, request.url.path == "/api/reference"
            )

    def remote(command: str, payload: bytes) -> Response:
        assert archive is not None
        try:
            values = json.loads(payload)
            if command == "search":
                return JSONResponse(
                    {"results": archive.search(values["query"].strip())}
                )
            raw = archive.retrieve(values["handle"])
            return process(raw, False, command == "reference")
        except InvalidFilm as exc:
            return JSONResponse({"error": str(exc)}, status_code=422)
        except Exception:  # noqa: BLE001 - never propagate PACS payloads, URLs or authorization
            return JSONResponse(
                {
                    "error": "Không đọc được dữ liệu PACS. Kiểm tra kết nối và quyền truy cập."
                },
                status_code=502,
            )

    async def pacs(request: Request) -> Response:
        command = request.path_params["command"]
        if archive is None or command not in {"search", "analyze", "reference"}:
            return JSONResponse({"error": "Chưa cấu hình PACS."}, status_code=404)
        if request.headers.get("content-type") != "application/json":
            return JSONResponse({"error": "Cần dữ liệu JSON."}, status_code=415)
        if busy.locked():
            return JSONResponse({"error": "Máy đang xử lý phim khác."}, status_code=429)
        async with busy:
            payload = bytearray()
            async for chunk in request.stream():
                if len(payload) + len(chunk) > 512:
                    return JSONResponse({"error": "Yêu cầu quá dài."}, status_code=413)
                payload.extend(chunk)
            return await run_in_threadpool(remote, command, bytes(payload))

    return Starlette(
        routes=[
            Route("/api/health", health),
            Route("/api/status", status),
            Route("/api/sample", demo),
            Route("/api/analyze", analyze, methods=["POST"]),
            Route("/api/reference", analyze, methods=["POST"]),
            Route("/api/pacs/{command}", pacs, methods=["POST"]),
            Mount("/", app=StaticFiles(directory=STATIC, html=True)),
        ],
        middleware=[
            Middleware(
                TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]"]
            ),
            Middleware(LocalOnly),
        ],
    )
