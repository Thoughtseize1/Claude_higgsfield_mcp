"""FastMCP server exposing Higgsfield Unlimited tools."""

from __future__ import annotations

import asyncio
import base64
import logging
import mimetypes
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from curl_cffi.requests import AsyncSession
from mcp.server.fastmcp import Context, FastMCP

from .auth import TokenManager
from .client import HiggsfieldClient
from .config import (
    AUDIO_MODELS,
    IMAGE_MODELS,
    VIDEO_MODELS,
    Settings,
    all_models,
    configure_logging,
    model_category,
    resolve_dimensions,
    resolve_model,
    resolve_video_endpoint,
    ASPECT_DIMENSIONS,
)
from .errors import (
    AuthError,
    ConfigError,
    HiggsfieldError,
    JobNotFoundError,
)
from .helpers import (
    ext_from_url,
    log_background_task_result,
    mark_picture_result,
    pending_picture_prompts,
    read_prompt_records_from_json,
    resolve_inputs,
    run_job_to_completion,
    safe_filename,
    submit_and_run_image_job,
    submit_and_run_video_job,
    validate_resolution,
    write_prompt_records_to_json,
)
from .registry import JobRecord, JobRegistry

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Lifespan: shared resources for the server
# ─────────────────────────────────────────────

@dataclass
class AppContext:
    settings: Settings
    http: AsyncSession
    tokens: TokenManager
    client: HiggsfieldClient
    registry: JobRegistry


@asynccontextmanager
async def lifespan(server: FastMCP) -> AsyncIterator[AppContext]:
    settings = Settings.from_env()
    configure_logging(settings.log_level)

    # curl_cffi impersonates a real Chrome TLS handshake, defeating the
    # Cloudflare bot challenge that blocks default aiohttp/requests on
    # fnf.higgsfield.ai's /jobs/* endpoints.
    session_kwargs: dict = {
        "impersonate": "chrome131",
        "timeout": 120,
        "headers": {
            "Origin": "https://higgsfield.ai",
            "Referer": "https://higgsfield.ai/",
        },
    }
    if settings.cf_clearance:
        session_kwargs["cookies"] = {"cf_clearance": settings.cf_clearance}
    http = AsyncSession(**session_kwargs)

    tokens = TokenManager(settings.session_id, settings.clerk_cookie)
    client = HiggsfieldClient(http, tokens, cf_clearance=settings.cf_clearance, datadome_clientid=settings.datadome_clientid)
    registry = JobRegistry(settings.max_concurrent)

    settings.output_dir.mkdir(parents=True, exist_ok=True)

    log.info(
        "Higgsfield Unlimited MCP ready (model=%s, res=%s, slots=%d)",
        settings.default_model, settings.default_resolution, settings.max_concurrent,
    )
    log.info("Output directory (default): %s", settings.output_dir)

    try:
        yield AppContext(
            settings=settings, http=http, tokens=tokens,
            client=client, registry=registry,
        )
    finally:
        await http.close()
        log.info("Server shutdown complete")


mcp = FastMCP("claude-higgsfield", lifespan=lifespan)


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _ctx(ctx: Context) -> AppContext:
    return ctx.request_context.lifespan_context


def _video_output_dir(base: Optional[str], default: Path) -> Path:
    root = Path(base).expanduser() if base else default
    return root / "video"


def _compact_result(record: JobRecord | dict, *, kind: str) -> dict:
    data = record.to_dict() if isinstance(record, JobRecord) else record
    out = {
        "job_id": data.get("job_id"),
        "duration_seconds": data.get("duration_seconds"),
    }
    if kind in ("image", "video", "audio"):
        out["output_paths"] = data.get("output_paths", [])
    if kind in ("video", "audio"):
        out["model"] = data.get("model")
    return out


def _partition_tool_results(results: list[dict], *, kind: str) -> tuple[list[dict], list[dict]]:
    successful = [
        _compact_result(r, kind=kind)
        for r in results
        if r.get("status") == "completed"
    ]
    failed = [
        r
        for r in results
        if r.get("status") != "completed"
    ]
    return successful, failed


def _mark_picture_batch_result(
    item: dict[str, Any],
    record_results: list[dict[str, Any]],
    *,
    model: str,
) -> None:
    completed_results = [
        r for r in record_results
        if r.get("status") == "completed"
    ]
    failed_results = [
        r for r in record_results
        if r.get("status") != "completed"
    ]
    all_job_ids = [
        r.get("job_id")
        for r in record_results
        if r.get("job_id")
    ]
    completed_job_ids = [
        r.get("job_id")
        for r in completed_results
        if r.get("job_id")
    ]
    failed_job_ids = [
        r.get("job_id")
        for r in failed_results
        if r.get("job_id")
    ]

    item["picture_expected_count"] = len(record_results)
    item["picture_completed_count"] = len(completed_results)
    item["picture_failed_count"] = len(failed_results)
    item["picture_job_ids"] = all_job_ids
    item["picture_completed_job_ids"] = completed_job_ids
    item["picture_failed_job_ids"] = failed_job_ids

    if completed_results:
        merged = dict(completed_results[-1])
        merged["output_paths"] = [
            path
            for r in completed_results
            for path in r.get("output_paths", [])
        ]
        mark_picture_result(item, merged, model=str(merged.get("model") or model))
        if failed_results:
            item["picture_errors"] = [
                r.get("error") or str(r)
                for r in failed_results
            ]
        else:
            item["picture_errors"] = []
        return

    mark_picture_result(item, record_results[-1], model=str(record_results[-1].get("model") or model))
    item["picture_errors"] = [
        r.get("error") or str(r)
        for r in failed_results
    ]


def _prompt_json_status(records: list[dict[str, Any]]) -> dict:
    picture_done = 0
    video_done = 0
    prompt_count = 0
    for item in records:
        prompt = str(item.get("prompt", "")).strip()
        if prompt:
            prompt_count += 1
        if item.get("picture_generated") is True:
            picture_done += 1
        if item.get("video_generated") is True:
            video_done += 1
    return {
        "total_records": len(records),
        "prompt_count": prompt_count,
        "picture_completed": picture_done,
        "picture_pending": max(prompt_count - picture_done, 0),
        "video_completed": video_done,
        "video_pending": max(prompt_count - video_done, 0),
    }


def _compact_video_result(record: JobRecord | dict) -> dict:
    return _compact_result(record, kind="video")


def _compact_audio_result(record: JobRecord | dict) -> dict:
    return _compact_result(record, kind="audio")


# ─────────────────────────────────────────────
# Auth / account / status
# ─────────────────────────────────────────────

@mcp.tool()
async def auth_status(ctx: Context) -> dict:
    """Verify Clerk credentials by fetching a fresh JWT."""
    app = _ctx(ctx)
    try:
        await app.tokens.get_token(app.http, force=True)
        return {
            "ok": True,
            "session_id_prefix": app.settings.session_id[:12] + "...",
            "message": "Credentials valid; JWT acquired.",
        }
    except AuthError as e:
        return {"ok": False, "error": str(e)}


@mcp.tool()
async def account_info(ctx: Context) -> dict:
    """Get user plan info, credit balances, and unlimited mode status.

    Equivalent to the official MCP's `balance` + `transactions` combined.
    Returns `has_unlim`, plan type, and all per-feature credit balances.
    """
    app = _ctx(ctx)
    out: dict[str, Any] = {}
    try:
        out["user"] = await app.client.get_user()
    except HiggsfieldError as e:
        out["user_error"] = str(e)
    try:
        out["profile"] = await app.client.get_user_profile()
    except HiggsfieldError as e:
        out["profile_error"] = str(e)
    try:
        out["features"] = await app.client.get_user_features()
    except HiggsfieldError as e:
        out["features_error"] = str(e)
    return out


@mcp.tool()
async def concurrent_state(ctx: Context) -> dict:
    """Inspect concurrent-slot tier (4/8/12/16) for parallel generation."""
    app = _ctx(ctx)
    try:
        data = await app.client.get_concurrent_state()
    except HiggsfieldError as e:
        return {"ok": False, "error": str(e)}
    return {
        "ok": True,
        "remote_state": data,
        "local_max_concurrent": app.registry.max_concurrent,
        "local_active": app.registry.active_count,
    }


@mcp.tool()
async def queue_status(ctx: Context) -> dict:
    """Snapshot of the in-process job registry."""
    app = _ctx(ctx)
    return app.registry.snapshot()


# ─────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────

@mcp.tool()
async def list_models(category: Optional[str] = None) -> dict:
    """List all generation models supported by Higgsfield in unlimited mode.

    Args:
        category: filter to "image", "video", or "audio". Default: all.

    Returns 60+ models discovered from the live web app — every model the
    paid Higgsfield MCP exposes, plus video and audio models the official
    MCP doesn't expose at all.
    """
    catalog = all_models()
    if category:
        cat = category.lower()
        if cat not in catalog:
            return {"error": f"Unknown category '{category}'. Valid: {list(catalog)}"}
        return {category: [{"id": k, "description": v} for k, v in catalog[cat].items()]}
    return {
        "image": [{"id": k, "description": v} for k, v in IMAGE_MODELS.items()],
        "video": [{"id": k, "description": v} for k, v in VIDEO_MODELS.items()],
        "audio": [{"id": k, "description": v} for k, v in AUDIO_MODELS.items()],
        "totals": {
            "image": len(IMAGE_MODELS),
            "video": len(VIDEO_MODELS),
            "audio": len(AUDIO_MODELS),
        },
    }


@mcp.tool()
async def get_aspect_dimensions(aspect_ratio: str) -> dict:
    """Look up the canonical width/height for an aspect ratio."""
    if aspect_ratio not in ASPECT_DIMENSIONS:
        return {
            "error": f"Unknown aspect_ratio '{aspect_ratio}'",
            "supported": sorted(ASPECT_DIMENSIONS.keys()),
        }
    w, h = ASPECT_DIMENSIONS[aspect_ratio]
    return {"aspect_ratio": aspect_ratio, "width": w, "height": h}


# ─────────────────────────────────────────────
# Image generation
# ─────────────────────────────────────────────

@mcp.tool()
async def generate_image(
    ctx: Context,
    prompt: str,
    model: Optional[str] = None,
    resolution: Optional[str] = "2k",
    aspect_ratio: str = "16:9",
    width: Optional[int] = None,
    height: Optional[int] = None,
    batch_size: int = 1,
    input_images: Optional[list[str]] = None,
    input_files: Optional[list[str]] = None,
    wait: bool = True,
    download: bool = True,
    output_dir: Optional[str] = None,
    poll_timeout: int = 600,
    tags: Optional[list[str]] = None,
) -> dict:
    """Generate one image from a text prompt.

    Use this for a single prompt. For many prompts, use generate_image_batch.
    For prompts stored in a JSON prompt ledger, use generate_images_from_json
    and pass the JSON path; do not read the JSON yourself.

    Models: nano-banana-2 (default), nano-banana, flux-2, seedream-v4-5,
    openai-hazel, reve, z-image, plus more. Use list_models(category="image")
    when the user asks what models are available.

    Args:
        prompt: The text prompt to generate.
        model: Optional image model id. If omitted, uses the server default.
        resolution: Image quality: "1k", "2k", or "4k".
        aspect_ratio: Output shape such as "16:9", "9:16", "1:1", "4:3",
            "3:4", or "21:9".
        width: Optional explicit pixel width. Leave empty to derive from aspect_ratio.
        height: Optional explicit pixel height. Leave empty to derive from aspect_ratio.
        batch_size: Number of outputs in the same Higgsfield job, if supported.
        input_images: Already-uploaded Higgsfield/http(s) reference image URLs only.
            Do not put local file paths or folder paths here.
        input_files: Local reference file paths or directory paths to upload first.
            If the user gives a folder, pass the folder path as one string; do not
            inspect the folder or list its files yourself. The server will take up
            to 7 files from that folder.
        wait: If True, wait for completion. If False, return after queueing.
        download: If True, save completed outputs to output_dir.
        output_dir: Local directory for downloaded results. Defaults to server config.
        poll_timeout: Maximum seconds to wait for completion.
        tags: Optional local registry tags for this job.
    """
    app = _ctx(ctx)
    model = resolve_model(model or app.settings.default_model)
    resolution = validate_resolution(resolution or app.settings.default_resolution)
    w, h = resolve_dimensions(aspect_ratio, width, height)
    out_dir = Path(output_dir).expanduser() if output_dir else app.settings.output_dir

    try:
        resolved_inputs = await resolve_inputs(app, input_images, input_files)
    except (ConfigError, FileNotFoundError) as e:
        return {"error": str(e)}

    job_id = await app.client.submit_image_job(
        prompt=prompt, model=model, width=w, height=h,
        aspect_ratio=aspect_ratio, resolution=resolution,
        batch_size=batch_size, input_images=resolved_inputs,
    )
    record = JobRecord(
        job_id=job_id, prompt=prompt, model=model, resolution=resolution,
        aspect_ratio=aspect_ratio, width=w, height=h, batch_size=batch_size,
        tags=list(tags or []),
    )
    await app.registry.register(record)

    if not wait:
        asyncio.create_task(
            run_job_to_completion(
                app, record, output_dir=out_dir,
                download=download, poll_timeout=poll_timeout,
            )
        )
        return (await app.registry.get(job_id)).to_dict()

    try:
        final = await run_job_to_completion(
            app, record, output_dir=out_dir,
            download=download, poll_timeout=poll_timeout,
        )
        return final.to_dict()
    except HiggsfieldError as e:
        rec = await app.registry.get(job_id)
        return {**rec.to_dict(), "error": str(e)}


@mcp.tool()
async def generate_image_batch(
    ctx: Context,
    prompts: list[str],
    model: Optional[str] = None,
    resolution: Optional[str] = "2k",
    aspect_ratio: str = "16:9",
    width: Optional[int] = None,
    height: Optional[int] = None,
    batch_size: int = 1,
    input_images: Optional[list[str]] = None,
    input_files: Optional[list[str]] = None,
    output_dir: Optional[str] = None,
    poll_timeout: int = 600,
    tag_prefix: Optional[str] = None,
    wait: bool = True,
) -> dict:
    """Generate images for a list of prompts with controlled concurrency.

    Use this when the prompts are already provided as a list in the conversation.
    If the prompts live in a JSON prompt ledger, use generate_images_from_json
    instead and pass json_path; do not open or parse the JSON yourself.

    The server runs up to HIGGSFIELD_MAX_CONCURRENT jobs in parallel. Reference
    inputs are uploaded once and shared across every prompt.

    Args:
        prompts: List of prompt strings. One job is created per prompt.
        model: Optional image model id. If omitted, uses the server default.
        resolution: Image quality: "1k", "2k", or "4k".
        aspect_ratio: Output shape such as "16:9", "9:16", "1:1", "4:3",
            "3:4", or "21:9".
        width: Optional explicit pixel width. Leave empty to derive from aspect_ratio.
        height: Optional explicit pixel height. Leave empty to derive from aspect_ratio.
        batch_size: Number of outputs inside each Higgsfield job, if supported.
        input_images: Already-uploaded Higgsfield/http(s) reference image URLs only.
            Do not put local file paths or folder paths here.
        input_files: Local reference file paths or directory paths to upload first.
            If the user gives a folder, pass the folder path as one string; do not
            inspect the folder or enumerate files yourself. The server will take up
            to 7 files from that folder.
        output_dir: Local directory for downloaded results. Defaults to server config.
        poll_timeout: Maximum seconds to wait for each job.
        tag_prefix: Optional prefix for local registry tags.
        wait: If True, wait for all jobs. If False, return after queueing.
    """
    app = _ctx(ctx)
    if not prompts:
        return {"job_ids": [], "results": [], "error": "No prompts provided"}

    model = resolve_model(model or app.settings.default_model)
    resolution = validate_resolution(resolution or app.settings.default_resolution)
    w, h = resolve_dimensions(aspect_ratio, width, height)
    out_dir = Path(output_dir).expanduser() if output_dir else app.settings.output_dir

    # Upload local files ONCE, share across all prompts
    try:
        shared_inputs = await resolve_inputs(app, input_images, input_files)
    except (ConfigError, FileNotFoundError) as e:
        return {"job_ids": [], "results": [], "error": str(e)}

    tasks = [
        asyncio.create_task(
            submit_and_run_image_job(
                app,
                prompt=p,
                index=i,
                model=model,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                width=w,
                height=h,
                batch_size=batch_size,
                input_images=shared_inputs,
                output_dir=out_dir,
                download=True,
                poll_timeout=poll_timeout,
                tag_prefix=tag_prefix,
            )
        )
        for i, p in enumerate(prompts, 1)
    ]

    if not wait:
        for task in tasks:
            task.add_done_callback(log_background_task_result)
        return {
            "job_ids": [],
            "results": [],
            "message": (
                f"Queued {len(tasks)} jobs. Up to {app.registry.max_concurrent} "
                "will be submitted and processed concurrently."
            ),
        }

    results = await asyncio.gather(*tasks)
    job_ids = [r["job_id"] for r in results if r.get("job_id")]
    completed = sum(1 for r in results if r.get("status") == "completed")
    failed = sum(1 for r in results if r.get("status") in ("failed", "timeout"))
    return {
        "job_ids": job_ids, "results": results,
        "summary": {"submitted": len(job_ids), "completed": completed, "failed": failed},
    }


@mcp.tool()
async def generate_images_from_json(
    ctx: Context,
    json_path: str,
    limit: Optional[int] = None,
    images_per_prompt: int = 1,
    model: Optional[str] = None,
    resolution: Optional[str] = "2k",
    aspect_ratio: str = "16:9",
    width: Optional[int] = None,
    height: Optional[int] = None,
    input_images: Optional[list[str]] = None,
    input_files: Optional[list[str]] = None,
    output_dir: Optional[str] = None,
    poll_timeout: int = 600,
    tag_prefix: Optional[str] = None,
    wait: bool = True,
) -> dict:
    """Generate pending images from a JSON prompt ledger and update it in place.

    Use this when the user provides a JSON path. Important: Claude Code should
    not read, open, preview, or parse the JSON file itself. Pass the path string
    to json_path and let this server load records, filter pending prompts, run
    generation, and update the ledger.

    The JSON root must be a list of objects. Each object should contain prompt
    and picture_generated. Records where picture_generated is true are skipped.
    Completed records are updated with picture_generated=true, picture_path,
    picture_paths, picture_job_id, picture_job_ids, picture_model, and
    picture_generated_at. picture_paths stores every saved file path for that
    JSON record; picture_path stores the first path only for compatibility.
    Failed records keep picture_generated=false and get picture_error.

    Each pending prompt is repeated images_per_prompt times. Example: 3 pending
    JSON prompts and images_per_prompt=3 creates 9 jobs. Because one JSON record
    can then produce several files, picture_paths stores all output paths and
    picture_path stores the first path for compatibility.

    The batch queue keeps at most HIGGSFIELD_MAX_CONCURRENT jobs active at once.

    Args:
        json_path: Path to the JSON prompt ledger on the user's machine. Pass the
            path as a string exactly; do not inspect the file contents.
        limit: Optional maximum number of pending JSON records to process. This
            is applied before images_per_prompt expansion.
        images_per_prompt: How many separate image jobs to create for each pending
            prompt record. Use 1 for one image per record, 3 for three independent
            generations per pending record.
        model: Optional image model id. If omitted, uses the server default.
        resolution: Image quality: "1k", "2k", or "4k".
        aspect_ratio: Output shape such as "16:9", "9:16", "1:1", "4:3",
            "3:4", or "21:9".
        width: Optional explicit pixel width. Leave empty to derive from aspect_ratio.
        height: Optional explicit pixel height. Leave empty to derive from aspect_ratio.
        input_images: Already-uploaded Higgsfield/http(s) reference image URLs only.
            Do not put local file paths or folder paths here.
        input_files: Local reference file paths or directory paths to upload first.
            If the user gives a folder of references, pass the folder path as one
            string in this parameter. Do not inspect the folder or list files; the
            server expands it and uses up to 7 files.
        output_dir: Local directory for downloaded results. Defaults to server config.
        poll_timeout: Maximum seconds to wait for each job.
        tag_prefix: Optional prefix for local registry tags.
        wait: Must be True for JSON accounting, because the ledger is updated
            after completed/failed results are known.
    """
    app = _ctx(ctx)

    if not wait:
        return {"error": "generate_images_from_json requires wait=true so the JSON ledger can be updated accurately"}
    if limit is not None and limit < 1:
        return {"error": "limit must be >= 1 when provided"}
    if images_per_prompt < 1:
        return {"error": "images_per_prompt must be >= 1"}

    try:
        records = read_prompt_records_from_json(json_path)
    except (ConfigError, FileNotFoundError) as e:
        return {"error": str(e)}

    all_pending = pending_picture_prompts(records)
    selected_pending = all_pending[:limit] if limit is not None else all_pending
    if not selected_pending:
        return {
            "status": "completed",
            "json_path": str(Path(json_path).expanduser()),
            "updated_json": str(Path(json_path).expanduser()),
            "summary": {
                **_prompt_json_status(records),
                "pending_before": len(all_pending),
                "selected_records": 0,
                "images_per_prompt": images_per_prompt,
                "submitted_prompt_count": 0,
                "completed": 0,
                "failed": 0,
            },
            "successful": [],
            "failed": [],
        }

    expanded_jobs = [
        (record_index, prompt)
        for record_index, prompt in selected_pending
        for _ in range(images_per_prompt)
    ]
    expanded_prompts = [
        prompt
        for _, prompt in expanded_jobs
    ]

    await ctx.info(
        f"JSON selected {len(selected_pending)} pending records into {len(expanded_prompts)} image jobs"
    )

    result = await generate_image_batch(
        ctx=ctx,
        prompts=expanded_prompts,
        model=model,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        width=width,
        height=height,
        batch_size=1,
        input_images=input_images,
        input_files=input_files,
        output_dir=output_dir,
        poll_timeout=poll_timeout,
        tag_prefix=tag_prefix,
        wait=wait,
    )

    results = result.get("results", [])
    if result.get("error") and not results:
        return {
            "status": "failed",
            "json_path": str(Path(json_path).expanduser()),
            "summary": {
                **_prompt_json_status(records),
                "pending_before": len(all_pending),
                "selected_records": len(selected_pending),
                "images_per_prompt": images_per_prompt,
                "submitted_prompt_count": 0,
                "completed": 0,
                "failed": len(expanded_prompts),
            },
            "error": result["error"],
        }

    resolved_model = resolve_model(model or app.settings.default_model)
    grouped_results: dict[int, list[dict[str, Any]]] = {}
    for (record_index, _), job_result in zip(expanded_jobs, results):
        grouped_results.setdefault(record_index, []).append(job_result)

    for record_index, record_results in grouped_results.items():
        _mark_picture_batch_result(
            records[record_index],
            record_results,
            model=resolved_model,
        )

    try:
        write_prompt_records_to_json(json_path, records)
    except OSError as e:
        return {
            "error": f"Image jobs finished but JSON ledger update failed: {e}",
            "json_path": str(Path(json_path).expanduser()),
        }

    successful, failed = _partition_tool_results(results, kind="image")
    status = "completed" if not failed else "completed_with_errors"

    return {
        "status": status,
        "json_path": str(Path(json_path).expanduser()),
        "updated_json": str(Path(json_path).expanduser()),
        "summary": {
            **_prompt_json_status(records),
            "pending_before": len(all_pending),
            "selected_records": len(selected_pending),
            "images_per_prompt": images_per_prompt,
            "submitted_prompt_count": len(expanded_prompts),
            "completed": len(successful),
            "failed": len(failed),
        },
        "successful": successful,
        "failed": failed,
    }


@mcp.tool()
async def prompt_json_status(json_path: str) -> dict:
    """Return compact generation counters for a JSON prompt ledger.

    Claude Code should pass json_path directly and should not read or parse the
    JSON file itself. This returns counts only, never the prompt text.
    """
    try:
        records = read_prompt_records_from_json(json_path)
    except (ConfigError, FileNotFoundError) as e:
        return {"error": str(e)}

    return {
        "json_path": str(Path(json_path).expanduser()),
        "summary": _prompt_json_status(records),
    }


# ─────────────────────────────────────────────
# Storyboard (multi-shot continuity)
# ─────────────────────────────────────────────

@mcp.tool()
async def generate_storyboard(
    ctx: Context,
    prompts: list[str],
    reference_images: Optional[list[str]] = None,
    reference_files: Optional[list[str]] = None,
    aspect_ratio: str = "9:16",
    width: Optional[int] = None,
    height: Optional[int] = None,
    resolution: Optional[str] = None,
    output_dir: Optional[str] = None,
    poll_timeout: int = 600,
    tag_prefix: str = "shot",
    wait: bool = True,
) -> dict:
    """Generate a multi-shot storyboard with character/style continuity.

    Uses nano-banana-2-shots, Higgsfield's dedicated multi-shot endpoint. Use
    this when multiple prompts should preserve the same character, object, style,
    palette, or reference look across shots.

    Args:
        prompts: One prompt per shot.
        reference_images: Already-uploaded Higgsfield/http(s) reference image URLs.
            Do not put local file paths or folder paths here.
        reference_files: Local reference file paths or directory paths to upload
            once and share across all shots. If the user gives a folder, pass the
            folder path as one string; do not inspect the folder or list files
            yourself. The server will take up to 7 files from that folder.
        aspect_ratio: Output shape, usually "9:16" for vertical storyboard shots.
        width: Optional explicit pixel width. Leave empty to derive from aspect_ratio.
        height: Optional explicit pixel height. Leave empty to derive from aspect_ratio.
        resolution: Image quality: "1k", "2k", or "4k".
        output_dir: Local directory for downloaded results. Defaults to server config.
        poll_timeout: Maximum seconds to wait for each shot.
        tag_prefix: Prefix for local registry tags, followed by the shot number.
        wait: If True, wait for all shots. If False, return after queueing.

    At least one reference image URL or reference file/folder path is required.
    """
    app = _ctx(ctx)
    if not prompts:
        return {"error": "No prompts provided"}
    if not reference_images and not reference_files:
        return {
            "error": (
                "nano-banana-2-shots requires at least one reference image. "
                "Pass reference_images=[...URLs] or reference_files=[...local paths]."
            )
        }

    resolution = validate_resolution(resolution or app.settings.default_resolution)
    w, h = resolve_dimensions(aspect_ratio, width, height)
    out_dir = Path(output_dir).expanduser() if output_dir else app.settings.output_dir

    # Upload local refs ONCE, reused across every shot
    try:
        shared_refs = await resolve_inputs(app, reference_images, reference_files)
    except (ConfigError, FileNotFoundError) as e:
        return {"error": str(e)}

    records: list[JobRecord] = []
    for i, p in enumerate(prompts, 1):
        try:
            job_id = await app.client.submit_image_job(
                prompt=p, model="nano-banana-2-shots",
                width=w, height=h,
                aspect_ratio=aspect_ratio, resolution=resolution,
                batch_size=1, input_images=shared_refs,
                is_storyboard=True,
            )
            record = JobRecord(
                job_id=job_id, prompt=p, model="nano-banana-2-shots",
                resolution=resolution, aspect_ratio=aspect_ratio,
                width=w, height=h, batch_size=1,
                tags=[f"{tag_prefix}_{i:02d}"],
            )
            await app.registry.register(record)
            records.append(record)
        except HiggsfieldError as e:
            log.error("Storyboard shot %d submission failed: %s", i, e)

    job_ids = [r.job_id for r in records]

    if not wait:
        for r in records:
            asyncio.create_task(
                run_job_to_completion(
                    app, r, output_dir=out_dir,
                    download=True, poll_timeout=poll_timeout,
                )
            )
        return {
            "job_ids": job_ids, "results": [],
            "message": f"Queued {len(records)} storyboard shots. Use queue_status to track.",
            "shared_refs": shared_refs,
        }

    async def _wrap(r: JobRecord) -> dict:
        try:
            final = await run_job_to_completion(
                app, r, output_dir=out_dir,
                download=True, poll_timeout=poll_timeout,
            )
            return final.to_dict()
        except HiggsfieldError as e:
            rec = await app.registry.get(r.job_id)
            return {**rec.to_dict(), "error": str(e)}

    results = await asyncio.gather(*(_wrap(r) for r in records))
    completed = sum(1 for r in results if r.get("status") == "completed")
    failed = sum(1 for r in results if r.get("status") in ("failed", "timeout"))
    return {
        "job_ids": job_ids,
        "results": results,
        "shared_refs": shared_refs,
        "summary": {"submitted": len(records), "completed": completed, "failed": failed},
    }


# ─────────────────────────────────────────────
# Video generation
# ─────────────────────────────────────────────

@mcp.tool()
async def generate_video(
    ctx: Context,
    prompt: str,
    model: str = "kling-v2-5-turbo",
    aspect_ratio: str = "16:9",
    duration: int = 5,
    resolution: str = "1080",
    input_images: Optional[list[str]] = None,
    input_files: Optional[list[str]] = None,
    input_video: Optional[str] = None,
    audio: bool = False,
    seed: Optional[int] = None,
    extra_params: Optional[dict] = None,
    wait: bool = True,
    download: bool = True,
    output_dir: Optional[str] = None,
    poll_timeout: int = 1200,
    tags: Optional[list[str]] = None,
) -> dict:
    """Generate a video from a text prompt and optional references.

    Currently verified video models: kling-v2-5-turbo and kling2-6. Use
    list_models(category="video") to see the active endpoint-mapped models.

    For the Higgsfield web app's Kling image-to-video flow, pass one local
    reference image or folder through input_files. The server uploads it and
    sends the first resolved reference as params.input_image, matching the
    browser payload. The /jobs endpoint is mapped from the selected model:
    kling-v2-5-turbo -> /jobs/kling; kling2-6 -> /jobs/kling2-6.
    Put Kling-specific browser fields in extra_params, for example:
      {
        "model": "kling-v2-5-turbo",
        "motion_id": "7077cde8-7947-46d6-aea2-dbf2ff9d441c",
        "mode": "pro",
        "cfg_scale": 0.5,
        "enhance_prompt": true,
        "camera_control": null,
        "input_image_end": null,
        "width": 2752,
        "height": 1536
      }

    Args:
        prompt: Text prompt for the video.
        model: Video model id. Default is seedance.
        aspect_ratio: Output shape such as "16:9", "9:16", "1:1", "4:3",
            "3:4", or "21:9".
        duration: Video length in seconds. Typical values are 5 or 10, model-specific.
        resolution: Video resolution as a string, usually "480", "720", or "1080".
            For Kling web-app parity, use "1080p".
        input_images: Already-uploaded Higgsfield/http(s) reference image URLs only.
            Do not put local file paths or folder paths here.
        input_files: Local reference image paths or directory paths to upload first.
            If the user gives a folder, pass the folder path as one string; do not
            inspect the folder or enumerate files yourself. The server will take up
            to 7 files from that folder.
        input_video: Optional existing video URL for vid2vid or extend workflows.
        audio: Whether to generate audio, if the chosen model supports it.
        seed: Optional random seed.
        extra_params: Model-specific fields merged into the request body. Use this
            for options not exposed as first-class parameters.
        wait: If True, wait for completion. If False, return after queueing.
        download: If True, save completed outputs to output_dir.
        output_dir: Local directory for downloaded results. Defaults to server config.
        poll_timeout: Maximum seconds to wait for completion.
        tags: Optional local registry tags for this job.

    Each video model has different required fields. A 422 response usually says
    which params should be added through extra_params.
    """
    app = _ctx(ctx)
    requested_model = resolve_model(model)
    endpoint_model = resolve_video_endpoint(requested_model)
    video_extra_params = dict(extra_params or {})
    if endpoint_model != requested_model:
        video_extra_params.setdefault("model", requested_model)

    if model_category(endpoint_model) not in ("video", "unknown"):
        return {"error": f"'{requested_model}' is not a video model. Try list_models(category='video')."}
    if endpoint_model == "kling" and resolution == "1080":
        resolution = "1080p"
    out_dir = _video_output_dir(output_dir, app.settings.output_dir)

    try:
        resolved_inputs = await resolve_inputs(app, input_images, input_files)
    except (ConfigError, FileNotFoundError) as e:
        return {"error": str(e)}

    job_id = await app.client.submit_video_job(
        prompt=prompt, model=endpoint_model, aspect_ratio=aspect_ratio,
        duration=duration, resolution=resolution,
        input_images=resolved_inputs, input_video=input_video,
        audio=audio, seed=seed, extra_params=video_extra_params,
    )
    record = JobRecord(
        job_id=job_id, prompt=prompt, model=requested_model, resolution=resolution,
        aspect_ratio=aspect_ratio, width=0, height=0, batch_size=1,
        tags=list(tags or []),
    )
    await app.registry.register(record)

    if not wait:
        asyncio.create_task(
            run_job_to_completion(
                app, record, output_dir=out_dir,
                download=download, poll_timeout=poll_timeout, default_ext="mp4",
            )
        )
        return _compact_video_result(await app.registry.get(job_id))

    try:
        final = await run_job_to_completion(
            app, record, output_dir=out_dir,
            download=download, poll_timeout=poll_timeout, default_ext="mp4",
        )
        return _compact_video_result(final)
    except HiggsfieldError as e:
        rec = await app.registry.get(job_id)
        return {**rec.to_dict(), "error": str(e)}


@mcp.tool()
async def generate_video_batch(
    ctx: Context,
    prompts: list[str],
    model: str = "kling-v2-5-turbo",
    aspect_ratio: str = "16:9",
    duration: int = 5,
    resolution: str = "1080",
    input_images: Optional[list[str]] = None,
    input_files: Optional[list[str]] = None,
    input_video: Optional[str] = None,
    audio: bool = False,
    seed: Optional[int] = None,
    extra_params: Optional[dict] = None,
    output_dir: Optional[str] = None,
    poll_timeout: int = 1200,
    tag_prefix: Optional[str] = "video",
    wait: bool = True,
    download: bool = True,
) -> dict:
    """Generate videos for a list of prompts with controlled concurrency.

    Use this for multiple video prompts. The server runs up to
    HIGGSFIELD_MAX_CONCURRENT jobs in parallel, holding a slot from job submit
    until completion, matching generate_image_batch's queue behavior.

    Local reference files or folders must be passed via input_files. If a folder
    is provided, pass the folder path as one string; do not inspect or enumerate
    it yourself. The server uploads references once and shares them across every
    video job.
    Downloaded videos are always saved under a "video" subdirectory inside
    output_dir, or inside the server's default output directory.

    Supported Kling model endpoint map:
    - kling-v2-5-turbo -> /jobs/kling, with params.model="kling-v2-5-turbo"
    - kling2-6 -> /jobs/kling2-6
    """
    app = _ctx(ctx)
    if not prompts:
        return {"job_ids": [], "results": [], "error": "No prompts provided"}

    requested_model = resolve_model(model)
    endpoint_model = resolve_video_endpoint(requested_model)
    video_extra_params = dict(extra_params or {})
    if endpoint_model != requested_model:
        video_extra_params.setdefault("model", requested_model)

    if model_category(endpoint_model) not in ("video", "unknown"):
        return {
            "job_ids": [],
            "results": [],
            "error": f"'{requested_model}' is not a video model. Try list_models(category='video').",
        }
    if endpoint_model == "kling" and resolution == "1080":
        resolution = "1080p"
    out_dir = _video_output_dir(output_dir, app.settings.output_dir)

    try:
        shared_inputs = await resolve_inputs(app, input_images, input_files)
    except (ConfigError, FileNotFoundError) as e:
        return {"job_ids": [], "results": [], "error": str(e)}

    tasks = [
        asyncio.create_task(
            submit_and_run_video_job(
                app,
                prompt=p,
                index=i,
                model=endpoint_model,
                record_model=requested_model,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                duration=duration,
                input_images=shared_inputs,
                input_video=input_video,
                audio=audio,
                seed=seed,
                extra_params=video_extra_params,
                output_dir=out_dir,
                download=download,
                poll_timeout=poll_timeout,
                tag_prefix=tag_prefix,
            )
        )
        for i, p in enumerate(prompts, 1)
    ]

    if not wait:
        for task in tasks:
            task.add_done_callback(log_background_task_result)
        return {
            "job_ids": [],
            "results": [],
            "message": (
                f"Queued {len(tasks)} video jobs. Up to {app.registry.max_concurrent} "
                "will be submitted and processed concurrently."
            ),
        }

    results = await asyncio.gather(*tasks)
    job_ids = [r["job_id"] for r in results if r.get("job_id")]
    successful, failed_results = _partition_tool_results(results, kind="video")
    return {
        "job_ids": job_ids,
        "results": [*successful, *failed_results],
        "summary": {
            "submitted": len(job_ids),
            "completed": len(successful),
            "failed": len(failed_results),
        },
    }


# ─────────────────────────────────────────────
# Audio (text-to-speech)
# ─────────────────────────────────────────────

@mcp.tool()
async def generate_audio(
    ctx: Context,
    text: str,
    voice: Optional[str] = None,
    model: str = "text2speech",
    extra_params: Optional[dict] = None,
    wait: bool = True,
    download: bool = True,
    output_dir: Optional[str] = None,
    poll_timeout: int = 600,
) -> dict:
    """Submit an audio (text-to-speech) generation in unlimited mode."""
    app = _ctx(ctx)
    out_dir = Path(output_dir).expanduser() if output_dir else app.settings.output_dir

    job_id = await app.client.submit_audio_job(
        text=text, model=model, voice=voice, extra_params=extra_params,
    )
    record = JobRecord(
        job_id=job_id, prompt=text[:200], model=model, resolution="",
        aspect_ratio="", width=0, height=0, batch_size=1,
    )
    await app.registry.register(record)

    if not wait:
        asyncio.create_task(
            run_job_to_completion(
                app, record, output_dir=out_dir,
                download=download, poll_timeout=poll_timeout, default_ext="mp3",
            )
        )
        return _compact_audio_result(await app.registry.get(job_id))

    try:
        final = await run_job_to_completion(
            app, record, output_dir=out_dir,
            download=download, poll_timeout=poll_timeout, default_ext="mp3",
        )
        return _compact_audio_result(final)
    except HiggsfieldError as e:
        rec = await app.registry.get(job_id)
        return {**rec.to_dict(), "error": str(e)}


# ─────────────────────────────────────────────
# Generic generate (any model + raw params)
# ─────────────────────────────────────────────

@mcp.tool()
async def generate_raw(
    ctx: Context,
    model: str,
    params: dict,
    top_level: Optional[dict] = None,
    wait: bool = True,
    download: bool = True,
    output_dir: Optional[str] = None,
    poll_timeout: int = 600,
    default_ext: str = "png",
) -> dict:
    """Submit a raw Higgsfield job with a custom params dict.

    Use this only when the dedicated tools do not expose the needed model shape.
    The server injects use_unlim=true automatically. Prefer generate_image,
    generate_image_batch, generate_images_from_json, generate_storyboard, or
    generate_video when they match the task.

    Args:
        model: Model id, for example "face-swap" or "nano-banana-2-upscale".
        params: Full model-specific params dict.
        top_level: Optional extra top-level request body fields.
        wait: If True, wait for completion. If False, return after queueing.
        download: If True, save completed outputs to output_dir.
        output_dir: Local directory for downloaded results. Defaults to server config.
        poll_timeout: Maximum seconds to wait for completion.
        default_ext: File extension to use when result URLs do not include one.
    """
    app = _ctx(ctx)
    out_dir = Path(output_dir).expanduser() if output_dir else app.settings.output_dir

    job_id = await app.client.submit_job(model=model, params=params, top_level=top_level)
    record = JobRecord(
        job_id=job_id, prompt=str(params.get("prompt", ""))[:200],
        model=resolve_model(model),
        resolution=str(params.get("resolution", "")),
        aspect_ratio=str(params.get("aspect_ratio", "")),
        width=int(params.get("width", 0) or 0),
        height=int(params.get("height", 0) or 0),
        batch_size=int(params.get("batch_size", 1) or 1),
    )
    await app.registry.register(record)

    if not wait:
        asyncio.create_task(
            run_job_to_completion(
                app, record, output_dir=out_dir,
                download=download, poll_timeout=poll_timeout, default_ext=default_ext,
            )
        )
        return (await app.registry.get(job_id)).to_dict()

    try:
        final = await run_job_to_completion(
            app, record, output_dir=out_dir,
            download=download, poll_timeout=poll_timeout, default_ext=default_ext,
        )
        return final.to_dict()
    except HiggsfieldError as e:
        rec = await app.registry.get(job_id)
        return {**rec.to_dict(), "error": str(e)}


# ─────────────────────────────────────────────
# Job tracking
# ─────────────────────────────────────────────

@mcp.tool()
async def check_job(ctx: Context, job_id: str, refresh: bool = True) -> dict:
    """Get the current state of a job (local registry + remote refresh)."""
    app = _ctx(ctx)
    try:
        record = await app.registry.get(job_id)
    except JobNotFoundError:
        record = None

    result: dict[str, Any] = {}
    if record is not None:
        result["local"] = record.to_dict()

    if refresh:
        try:
            remote = await app.client.get_job_status(job_id)
            result["remote"] = remote
        except HiggsfieldError as e:
            result["remote_error"] = str(e)

    if not result:
        return {"error": f"Job {job_id} not found locally and no refresh requested"}
    return result


@mcp.tool()
async def wait_for_job(
    ctx: Context,
    job_id: str,
    timeout: int = 600,
    download: bool = True,
    output_dir: Optional[str] = None,
    default_ext: str = "png",
) -> dict:
    """Block until the named job completes, then optionally download."""
    app = _ctx(ctx)
    try:
        record = await app.registry.get(job_id)
    except JobNotFoundError:
        record = JobRecord(
            job_id=job_id, prompt="(unknown)", model="(unknown)",
            resolution="(unknown)", aspect_ratio="", width=0, height=0,
            batch_size=1,
        )
        await app.registry.register(record)

    if record.status == "completed":
        return record.to_dict()

    out_dir = Path(output_dir).expanduser() if output_dir else app.settings.output_dir
    try:
        final = await run_job_to_completion(
            app, record, output_dir=out_dir,
            download=download, poll_timeout=timeout, default_ext=default_ext,
        )
        return final.to_dict()
    except HiggsfieldError as e:
        rec = await app.registry.get(job_id)
        return {**rec.to_dict(), "error": str(e)}


@mcp.tool()
async def list_jobs(ctx: Context, status: Optional[str] = None, limit: int = 50) -> dict:
    """List jobs in the local registry."""
    app = _ctx(ctx)
    records = await app.registry.list(status=status)
    records.sort(key=lambda r: r.submitted_at, reverse=True)
    return {
        "count": len(records),
        "jobs": [r.to_dict() for r in records[:limit]],
        "snapshot": app.registry.snapshot(),
    }


@mcp.tool()
async def cancel_job(ctx: Context, job_id: str) -> dict:
    """Cancel an in-progress job. Verified live: DELETE /jobs/{id}.

    Useful for long-running video jobs (5–10 min) you started by accident or
    that you no longer need. Returns immediately; the job's terminal status
    will become "cancelled" (or "canceled") on the next poll.
    """
    app = _ctx(ctx)
    try:
        result = await app.client.cancel_job(job_id)
        try:
            await app.registry.update(job_id, status="failed", error="cancelled by user")
        except JobNotFoundError:
            pass
        return {"ok": True, "job_id": job_id, "response": result}
    except HiggsfieldError as e:
        return {"ok": False, "job_id": job_id, "error": str(e)}


@mcp.tool()
async def show_generations(ctx: Context, limit: int = 20) -> dict:
    """List recent generations from your Higgsfield account (server-side history).

    Equivalent to the official MCP's `show_generations`. Hits /jobs/accessible.
    """
    app = _ctx(ctx)
    try:
        return await app.client.list_recent_jobs(limit=limit)
    except HiggsfieldError as e:
        return {"error": str(e)}


@mcp.tool()
async def download_job_result(
    ctx: Context,
    job_id: str,
    output_dir: Optional[str] = None,
    overwrite: bool = False,
    default_ext: str = "png",
) -> dict:
    """Download a completed job's result(s) to disk."""
    app = _ctx(ctx)
    record = await app.registry.get(job_id)

    if record.status != "completed":
        return {"error": f"Job {job_id} status is '{record.status}', not completed"}

    urls = record.output_urls
    if not urls and record.last_status_payload:
        urls = HiggsfieldClient.extract_result_urls(record.last_status_payload)
    if not urls:
        remote = await app.client.get_job_status(job_id)
        urls = HiggsfieldClient.extract_result_urls(remote)
    if not urls:
        return {"error": f"No result URLs found for job {job_id}"}

    out_dir = Path(output_dir).expanduser() if output_dir else app.settings.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    saved: list[str] = []
    for i, url in enumerate(urls):
        ext = ext_from_url(url, default_ext)
        out_path = out_dir / safe_filename(record.prompt, record.job_id, i, ext)
        if out_path.exists() and not overwrite:
            saved.append(str(out_path) + " (already exists, skipped)")
            continue
        try:
            data = await app.client.download(url)
            out_path.write_bytes(data)
            saved.append(str(out_path))
        except Exception as e:
            saved.append(f"FAILED: {url} → {e}")

    await app.registry.update(
        job_id, output_urls=urls,
        output_paths=[Path(s) for s in saved if not s.startswith("FAILED")],
    )
    return {"job_id": job_id, "urls": urls, "saved": saved}


# ─────────────────────────────────────────────
# Workspaces
# ─────────────────────────────────────────────

@mcp.tool()
async def list_workspaces(ctx: Context) -> dict:
    """List your workspaces (teams). Equivalent to official MCP's `list_workspaces`."""
    app = _ctx(ctx)
    try:
        return {"workspaces": await app.client.list_workspaces()}
    except HiggsfieldError as e:
        return {"error": str(e)}


@mcp.tool()
async def workspace_details(ctx: Context) -> dict:
    """Get the active workspace's details (id, name, type, role)."""
    app = _ctx(ctx)
    try:
        return await app.client.get_workspace_details()
    except HiggsfieldError as e:
        return {"error": str(e)}


@mcp.tool()
async def workspace_wallet(ctx: Context) -> dict:
    """Get the active workspace's credit balance."""
    app = _ctx(ctx)
    try:
        return await app.client.get_workspace_wallet()
    except HiggsfieldError as e:
        return {"error": str(e)}


@mcp.tool()
async def workspace_members(ctx: Context) -> dict:
    """List members of the active workspace."""
    app = _ctx(ctx)
    try:
        return await app.client.get_workspace_members()
    except HiggsfieldError as e:
        return {"error": str(e)}


@mcp.tool()
async def workspace_usage(ctx: Context) -> dict:
    """Get the credit-usage chart for the active workspace."""
    app = _ctx(ctx)
    try:
        return await app.client.get_workspace_usage()
    except HiggsfieldError as e:
        return {"error": str(e)}


# ─────────────────────────────────────────────
# Media library
# ─────────────────────────────────────────────

@mcp.tool()
async def show_medias(
    ctx: Context,
    cursor: Optional[int] = None,
    limit: int = 20,
    kind: Optional[str] = None,
) -> dict:
    """List your media library (images & videos) with pagination.

    Equivalent to official MCP's `show_medias`. Hits /media/accessible.

    Args:
        cursor: pagination cursor from a previous response
        limit: page size
        kind: optional filter (e.g. "image" or "video")
    """
    app = _ctx(ctx)
    try:
        return await app.client.list_media(cursor=cursor, limit=limit, kind=kind)
    except HiggsfieldError as e:
        return {"error": str(e)}


@mcp.tool()
async def media_upload(
    ctx: Context,
    file_path: str,
    content_type: Optional[str] = None,
) -> dict:
    """Upload one local media file and return a reusable media descriptor.

    Usually you do not need this tool: generate_image, generate_image_batch,
    generate_images_from_json, generate_storyboard, and generate_video can upload
    local reference files through input_files/reference_files directly.

    Args:
        file_path: Path to one local file only. Do not pass a folder here.
        content_type: Optional MIME type override. Leave empty to auto-detect.

    Returns an uploaded descriptor with id/type/url. That descriptor or its URL
    can be reused later as input_images/reference_images.
    """
    app = _ctx(ctx)
    path = Path(file_path).expanduser()
    if not path.is_file():
        return {"error": f"File not found: {path}"}

    ct = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    try:
        data = path.read_bytes()
        result = await app.client.upload_media(data, filename=path.name, content_type=ct)
        return {"ok": True, "uploaded": result}
    except HiggsfieldError as e:
        return {"ok": False, "error": str(e)}
    except Exception as e:
        return {"ok": False, "error": f"upload failed: {e}"}


@mcp.tool()
async def media_status(ctx: Context, media_ids: list[str]) -> dict:
    """Check status of media items by ID."""
    app = _ctx(ctx)
    try:
        return await app.client.media_status(media_ids)
    except HiggsfieldError as e:
        return {"error": str(e)}


@mcp.tool()
async def media_download_batch(ctx: Context, media_ids: list[str]) -> dict:
    """Get bulk download URLs for media items by ID."""
    app = _ctx(ctx)
    try:
        return await app.client.media_download_batch(media_ids)
    except HiggsfieldError as e:
        return {"error": str(e)}


# ─────────────────────────────────────────────
# Assets / favourites
# ─────────────────────────────────────────────

@mcp.tool()
async def list_assets(ctx: Context, limit: int = 20, cursor: Optional[int] = None) -> dict:
    """List your assets."""
    app = _ctx(ctx)
    try:
        return await app.client.list_assets(limit=limit, cursor=cursor)
    except HiggsfieldError as e:
        return {"error": str(e)}


@mcp.tool()
async def list_favourites(ctx: Context) -> dict:
    """List your favourited assets."""
    app = _ctx(ctx)
    try:
        return await app.client.list_favourites()
    except HiggsfieldError as e:
        return {"error": str(e)}


@mcp.tool()
async def like_asset(ctx: Context, asset_id: str) -> dict:
    """Add an asset to favourites."""
    app = _ctx(ctx)
    try:
        return await app.client.like_asset(asset_id)
    except HiggsfieldError as e:
        return {"error": str(e)}


@mcp.tool()
async def unlike_asset(ctx: Context, asset_id: str) -> dict:
    """Remove an asset from favourites."""
    app = _ctx(ctx)
    try:
        return await app.client.unlike_asset(asset_id)
    except HiggsfieldError as e:
        return {"error": str(e)}


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
