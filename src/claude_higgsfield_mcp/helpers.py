"""Helper functions used by MCP tool handlers."""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import re
import shlex
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from .client import HiggsfieldClient
from .config import VALID_RESOLUTIONS
from .errors import ConfigError, HiggsfieldError, JobFailedError, JobTimeoutError
from .registry import JobRecord

log = logging.getLogger(__name__)

_SAFE_RE = re.compile(r"[^A-Za-z0-9_\-]+")


def is_url(value: str) -> bool:
    return value.startswith("http://") or value.startswith("https://")


def normalize_local_path(value: str) -> Path:
    """Accept plain paths and common shell-escaped paths copied from terminals."""
    stripped = value.strip()
    if "\\" in stripped or stripped.startswith(("'", '"')):
        try:
            parts = shlex.split(stripped)
            if len(parts) == 1:
                stripped = parts[0]
        except ValueError:
            pass
    return Path(stripped).expanduser()


def safe_filename(prompt: str, job_id: str, idx: int = 0, ext: str = "png") -> str:
    snippet = _SAFE_RE.sub("_", prompt[:40]).strip("_") or "result"
    suffix = f"_{idx}" if idx > 0 else ""
    return f"{snippet}_{job_id[:8]}{suffix}.{ext}"


def log_background_task_result(task: asyncio.Task) -> None:
    try:
        task.result()
    except asyncio.CancelledError:
        pass
    except Exception:
        log.exception("Background task crashed")


def ext_from_url(url: str, default: str = "png") -> str:
    base = url.split("?")[0]
    if "." in base.rsplit("/", 1)[-1]:
        ext = base.rsplit(".", 1)[-1].lower()
        if 1 <= len(ext) <= 5:
            return ext
    return default


def validate_resolution(resolution: str) -> str:
    res = resolution.lower().strip()
    if res not in VALID_RESOLUTIONS:
        raise ConfigError(
            f"Invalid resolution '{resolution}'. Must be one of: {sorted(VALID_RESOLUTIONS)}"
        )
    return res


def image_dimensions(file_bytes: bytes) -> tuple[int, int] | None:
    """Return image dimensions for common reference formats without dependencies."""
    if file_bytes.startswith(b"\x89PNG\r\n\x1a\n") and len(file_bytes) >= 24:
        return int.from_bytes(file_bytes[16:20], "big"), int.from_bytes(file_bytes[20:24], "big")

    if file_bytes.startswith(b"\xff\xd8"):
        i = 2
        while i + 9 < len(file_bytes):
            if file_bytes[i] != 0xFF:
                i += 1
                continue
            marker = file_bytes[i + 1]
            i += 2
            if marker in (0xD8, 0xD9):
                continue
            if i + 2 > len(file_bytes):
                break
            size = int.from_bytes(file_bytes[i:i + 2], "big")
            if size < 2 or i + size > len(file_bytes):
                break
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                return int.from_bytes(file_bytes[i + 5:i + 7], "big"), int.from_bytes(file_bytes[i + 3:i + 5], "big")
            i += size

    if file_bytes.startswith(b"RIFF") and file_bytes[8:12] == b"WEBP" and len(file_bytes) >= 30:
        chunk = file_bytes[12:16]
        if chunk == b"VP8X" and len(file_bytes) >= 30:
            width = int.from_bytes(file_bytes[24:27], "little") + 1
            height = int.from_bytes(file_bytes[27:30], "little") + 1
            return width, height
        if chunk == b"VP8 " and len(file_bytes) >= 30:
            return int.from_bytes(file_bytes[26:28], "little") & 0x3FFF, int.from_bytes(file_bytes[28:30], "little") & 0x3FFF
        if chunk == b"VP8L" and len(file_bytes) >= 25:
            bits = int.from_bytes(file_bytes[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1

    return None


def read_prompt_records_from_json(json_path: str) -> list[dict[str, Any]]:
    path = Path(json_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"json_path not found: {path}")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ConfigError(f"Invalid JSON in {path}: {e}") from e

    if not isinstance(data, list):
        raise ConfigError(f"JSON root must be a list of prompt objects: {path}")

    records: list[dict[str, Any]] = []
    for i, item in enumerate(data, 1):
        if not isinstance(item, dict):
            raise ConfigError(f"JSON item #{i} must be an object")
        records.append(item)
    return records


def write_prompt_records_to_json(json_path: str, records: list[dict[str, Any]]) -> None:
    path = Path(json_path).expanduser()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(records, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def pending_picture_prompts(records: list[dict[str, Any]]) -> list[tuple[int, str]]:
    pending: list[tuple[int, str]] = []
    for index, item in enumerate(records):
        if item.get("picture_generated") is True:
            continue
        prompt = str(item.get("prompt", "")).strip()
        if prompt:
            pending.append((index, prompt))
    return pending


def mark_picture_result(
    item: dict[str, Any],
    result: dict[str, Any],
    *,
    model: str,
) -> None:
    item["picture_attempts"] = int(item.get("picture_attempts") or 0) + 1
    item["picture_job_id"] = result.get("job_id") or item.get("picture_job_id", "")
    item["picture_model"] = model

    if result.get("status") == "completed":
        output_paths = [str(p) for p in result.get("output_paths", [])]
        item["picture_generated"] = True
        item["picture_paths"] = output_paths
        item["picture_generated_at"] = datetime.now().isoformat(timespec="seconds")
        item["picture_error"] = ""
    else:
        item["picture_generated"] = False
        item["picture_error"] = result.get("error") or str(result)


async def upload_local_files(app: Any, paths: list[str]) -> list[Any]:
    """Upload local files and return media descriptors.

    Skips entries that are already URLs (http:// or https://). Directory
    entries are expanded to at most 7 direct child files.
    """
    refs: list[Any] = []
    for entry in paths:
        if not entry:
            continue
        if is_url(entry):
            refs.append(entry)
            continue
        path = normalize_local_path(entry)

        if path.is_dir():
            try:
                upload_paths = sorted(p for p in path.iterdir() if p.is_file())[:7]
            except PermissionError as e:
                raise ConfigError(
                    f"Cannot read input directory: {path}. "
                    "Grant file access to the app/terminal running the MCP server, "
                    "or copy the reference files into this project folder and pass that path."
                ) from e
            if not upload_paths:
                raise FileNotFoundError(f"input directory has no files: {path}")
            log.info(
                "Expanding input directory %s to %d file(s): %s",
                path,
                len(upload_paths),
                [p.name for p in upload_paths],
            )
        elif path.is_file():
            upload_paths = [path]
        else:
            raise FileNotFoundError(f"input_file not found: {path}")

        for upload_path in upload_paths:
            ct = mimetypes.guess_type(upload_path.name)[0] or "application/octet-stream"
            try:
                data = upload_path.read_bytes()
            except PermissionError as e:
                raise ConfigError(
                    f"Cannot read input file: {upload_path}. "
                    "Grant file access to the app/terminal running the MCP server, "
                    "or copy the file into this project folder and pass that path."
                ) from e
            result = await app.client.upload_media(data, filename=upload_path.name, content_type=ct)
            url = (
                (isinstance(result, dict) and (
                    result.get("url") or result.get("file_url") or result.get("public_url")
                    or (isinstance(result.get("media"), dict) and result["media"].get("url"))
                    or (isinstance(result.get("data"), dict) and result["data"].get("url"))
                )) or None
            )
            if not url:
                raise HiggsfieldError(
                    f"Upload of {upload_path.name} succeeded but no URL in response: {result}"
                )
            dims = image_dimensions(data)
            if dims and isinstance(result, dict):
                result.setdefault("width", dims[0])
                result.setdefault("height", dims[1])
            refs.append(result)
    return refs


async def resolve_inputs(
    app: Any,
    input_images: Optional[list[str]],
    input_files: Optional[list[str]],
) -> list[Any]:
    """Combine pre-uploaded image URLs with newly-uploaded local files."""
    out: list[Any] = []
    for entry in input_images or []:
        if not entry:
            continue
        if not is_url(entry):
            raise ConfigError(
                "input_images accepts only http(s) image URLs. "
                "Pass local files or directories via input_files instead."
            )
        out.append(entry)

    if input_files:
        uploaded = await upload_local_files(app, input_files)
        out.extend(uploaded)
    return out


async def run_job_to_completion(
    app: Any,
    record: JobRecord,
    *,
    output_dir: Path,
    download: bool,
    poll_timeout: int,
    default_ext: str = "png",
) -> JobRecord:
    """Wait for a job, optionally download, update registry. Holds a slot."""
    async with app.registry.semaphore:
        await app.registry.mark_active()
        try:
            await app.registry.update(record.job_id, status="active")
            try:
                final = await app.client.poll_job(record.job_id, timeout=poll_timeout)
            except JobTimeoutError as e:
                await app.registry.update(record.job_id, status="timeout", error=str(e))
                raise
            except JobFailedError as e:
                await app.registry.update(record.job_id, status="failed", error=str(e))
                raise

            urls = HiggsfieldClient.extract_result_urls(final)
            paths: list[Path] = []
            if download and urls:
                output_dir.mkdir(parents=True, exist_ok=True)
                for i, url in enumerate(urls):
                    try:
                        data = await app.client.download(url)
                        ext = ext_from_url(url, default_ext)
                        out = output_dir / safe_filename(record.prompt, record.job_id, i, ext)
                        out.write_bytes(data)
                        paths.append(out)
                    except Exception as e:
                        log.warning("Download failed for %s: %s", url, e)

            await app.registry.update(
                record.job_id,
                status="completed",
                completed_at=time.time(),
                last_status_payload=final,
                output_urls=urls,
                output_paths=paths,
            )
            return await app.registry.get(record.job_id)
        finally:
            await app.registry.mark_inactive()


async def submit_and_run_image_job(
    app: Any,
    *,
    prompt: str,
    index: int,
    model: str,
    resolution: str,
    aspect_ratio: str,
    width: int,
    height: int,
    batch_size: int,
    input_images: list[str],
    output_dir: Path,
    download: bool,
    poll_timeout: int,
    tag_prefix: Optional[str],
) -> dict:
    """Submit one image job and hold a concurrency slot until it finishes."""
    async with app.registry.semaphore:
        await app.registry.mark_active()
        record: JobRecord | None = None
        try:
            job_id = await app.client.submit_image_job(
                prompt=prompt,
                model=model,
                width=width,
                height=height,
                aspect_ratio=aspect_ratio,
                resolution=resolution,
                batch_size=batch_size,
                input_images=input_images,
            )
            tags = [f"{tag_prefix}_{index:02d}"] if tag_prefix else []
            record = JobRecord(
                job_id=job_id,
                prompt=prompt,
                model=model,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                width=width,
                height=height,
                batch_size=batch_size,
                tags=tags,
            )
            await app.registry.register(record)
            await app.registry.update(job_id, status="active")

            try:
                final = await app.client.poll_job(job_id, timeout=poll_timeout)
            except JobTimeoutError as e:
                await app.registry.update(job_id, status="timeout", error=str(e))
                return {**(await app.registry.get(job_id)).to_dict(), "error": str(e)}
            except JobFailedError as e:
                await app.registry.update(job_id, status="failed", error=str(e))
                return {**(await app.registry.get(job_id)).to_dict(), "error": str(e)}

            urls = HiggsfieldClient.extract_result_urls(final)
            paths: list[Path] = []
            if download and urls:
                output_dir.mkdir(parents=True, exist_ok=True)
                for i, url in enumerate(urls):
                    try:
                        data = await app.client.download(url)
                        ext = ext_from_url(url, "png")
                        out = output_dir / safe_filename(prompt, job_id, i, ext)
                        out.write_bytes(data)
                        paths.append(out)
                    except Exception as e:
                        log.warning("Download failed for %s: %s", url, e)

            await app.registry.update(
                job_id,
                status="completed",
                completed_at=time.time(),
                last_status_payload=final,
                output_urls=urls,
                output_paths=paths,
            )
            return (await app.registry.get(job_id)).to_dict()
        except HiggsfieldError as e:
            if record is not None:
                await app.registry.update(record.job_id, status="failed", error=str(e))
                return {**(await app.registry.get(record.job_id)).to_dict(), "error": str(e)}
            log.error("Submission %d failed: %s", index, e)
            return {"status": "failed", "prompt": prompt, "index": index, "error": str(e)}
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if record is not None:
                await app.registry.update(record.job_id, status="failed", error=str(e))
                return {**(await app.registry.get(record.job_id)).to_dict(), "error": str(e)}
            log.exception("Submission %d crashed", index)
            return {"status": "failed", "prompt": prompt, "index": index, "error": str(e)}
        finally:
            await app.registry.mark_inactive()


async def submit_and_run_video_job(
    app: Any,
    *,
    prompt: str,
    index: int,
    model: str,
    record_model: str,
    resolution: str,
    aspect_ratio: str,
    duration: int,
    input_images: list[Any],
    input_video: Optional[str],
    audio: bool,
    seed: Optional[int],
    extra_params: Optional[dict[str, Any]],
    output_dir: Path,
    download: bool,
    poll_timeout: int,
    tag_prefix: Optional[str],
) -> dict:
    """Submit one video job and hold a concurrency slot until it finishes."""
    async with app.registry.semaphore:
        await app.registry.mark_active()
        record: JobRecord | None = None
        try:
            job_id = await app.client.submit_video_job(
                prompt=prompt,
                model=model,
                aspect_ratio=aspect_ratio,
                duration=duration,
                resolution=resolution,
                input_images=input_images,
                input_video=input_video,
                audio=audio,
                seed=seed,
                extra_params=extra_params,
            )
            tags = [f"{tag_prefix}_{index:02d}"] if tag_prefix else []
            record = JobRecord(
                job_id=job_id,
                prompt=prompt,
                model=record_model,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                width=0,
                height=0,
                batch_size=1,
                tags=tags,
            )
            await app.registry.register(record)
            await app.registry.update(job_id, status="active")

            try:
                final = await app.client.poll_job(job_id, timeout=poll_timeout)
            except JobTimeoutError as e:
                await app.registry.update(job_id, status="timeout", error=str(e))
                return {**(await app.registry.get(job_id)).to_dict(), "error": str(e)}
            except JobFailedError as e:
                await app.registry.update(job_id, status="failed", error=str(e))
                return {**(await app.registry.get(job_id)).to_dict(), "error": str(e)}

            urls = HiggsfieldClient.extract_result_urls(final)
            paths: list[Path] = []
            if download and urls:
                output_dir.mkdir(parents=True, exist_ok=True)
                for i, url in enumerate(urls):
                    try:
                        data = await app.client.download(url)
                        ext = ext_from_url(url, "mp4")
                        out = output_dir / safe_filename(prompt, job_id, i, ext)
                        out.write_bytes(data)
                        paths.append(out)
                    except Exception as e:
                        log.warning("Download failed for %s: %s", url, e)

            await app.registry.update(
                job_id,
                status="completed",
                completed_at=time.time(),
                last_status_payload=final,
                output_urls=urls,
                output_paths=paths,
            )
            return (await app.registry.get(job_id)).to_dict()
        except HiggsfieldError as e:
            if record is not None:
                await app.registry.update(record.job_id, status="failed", error=str(e))
                return {**(await app.registry.get(record.job_id)).to_dict(), "error": str(e)}
            log.error("Video submission %d failed: %s", index, e)
            return {"status": "failed", "prompt": prompt, "index": index, "error": str(e)}
        except asyncio.CancelledError:
            raise
        except Exception as e:
            if record is not None:
                await app.registry.update(record.job_id, status="failed", error=str(e))
                return {**(await app.registry.get(record.job_id)).to_dict(), "error": str(e)}
            log.exception("Video submission %d crashed", index)
            return {"status": "failed", "prompt": prompt, "index": index, "error": str(e)}
        finally:
            await app.registry.mark_inactive()
