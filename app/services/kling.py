"""
可灵 (Kling) AI 文生视频服务接入。

根据脚本段落分段生成视频，每个搜索词对应一个视频生成任务，
生成完成后下载到本地，供后续视频合成流程使用。

API 文档：https://klingai.com/document-api/
"""

import contextlib
import os
import tempfile
import time
from typing import List, Optional

import requests
from loguru import logger

from app.config import config
from app.utils import utils

# --------------------------------------------------------------------------- #
# 常量
# --------------------------------------------------------------------------- #

DEFAULT_BASE_URL = "https://api-beijing.klingai.com"
DEFAULT_MODEL = "kling-2.6"
DEFAULT_RESOLUTION = "720p"
DEFAULT_DURATION = 5  # 秒
DEFAULT_ASPECT_RATIO = "9:16"
DEFAULT_REQUEST_TIMEOUT = 30  # HTTP 请求超时（秒）
DEFAULT_POLL_INTERVAL = 5  # 轮询间隔（秒）
DEFAULT_TASK_TIMEOUT = 300  # 单个任务最长等待时间（秒）
DEFAULT_SUBMIT_INTERVAL = 0.5  # 任务提交间隔（秒），避免触发 API 限频
MAX_GENERATE_ATTEMPTS = 3  # 单任务最大重试次数

# --------------------------------------------------------------------------- #
# 模型能力元数据
#
# 不同模型支持的参数范围有差异，用元数据集中维护，避免在业务逻辑里散落 if/else。
# --------------------------------------------------------------------------- #

# 支持 audio 参数（"native" / "off"）的模型；其余模型不发送该字段
_MODELS_WITH_AUDIO = frozenset({"kling-3.0"})

# 各模型支持的合法 resolution 值
_MODEL_RESOLUTIONS: dict = {
    "kling-2.5-turbo": ("720p", "1080p"),
    "kling-2.6":       ("720p", "1080p"),
    "kling-3.0-turbo": ("720p", "1080p"),
    "kling-3.0":       ("720p", "1080p", "4k"),
}
# 未知模型的通用兜底
_DEFAULT_RESOLUTIONS = ("720p", "1080p")

# 各模型支持的合法 duration 值（秒）
_MODEL_DURATIONS: dict = {
    "kling-2.5-turbo": (5, 10),
    "kling-2.6":       (5, 10),
    "kling-3.0-turbo": tuple(range(3, 16)),   # 3~15
    "kling-3.0":       tuple(range(3, 16)),   # 3~15
}
_DEFAULT_DURATIONS = (5, 10)


def _allowed_resolutions(model: str) -> tuple:
    return _MODEL_RESOLUTIONS.get(model, _DEFAULT_RESOLUTIONS)


def _allowed_durations(model: str) -> tuple:
    return _MODEL_DURATIONS.get(model, _DEFAULT_DURATIONS)


# WebUI 可直接访问的公共接口 --------------------------------------------------

# 所有支持的模型，按推荐顺序排列（左=轻量/省钱，右=旗舰/高质量）
SUPPORTED_MODELS = ("kling-2.5-turbo", "kling-2.6", "kling-3.0-turbo", "kling-3.0")


def allowed_resolutions_for_model(model: str) -> tuple:
    """返回指定模型支持的分辨率列表（供 WebUI 下拉菜单使用）。"""
    return _allowed_resolutions(model)


def allowed_durations_for_model(model: str) -> tuple:
    """返回指定模型支持的时长列表（供 WebUI 下拉菜单使用）。"""
    return _allowed_durations(model)


def calc_scene_count(total_duration_seconds: int, clip_duration: int) -> int:
    """
    根据视频总时长和每段时长计算需要生成的场景数（分镜数量）。

    :param total_duration_seconds: 用户期望的视频总时长（秒），应为 clip_duration 的整数倍。
    :param clip_duration: 每段视频时长（秒）。
    :return: 需要生成的分镜场景数量（至少 1）。
    """
    if clip_duration <= 0:
        clip_duration = DEFAULT_DURATION
    count = max(1, round(total_duration_seconds / clip_duration))
    return count


class KlingError(RuntimeError):
    """可灵 API 通用异常。"""


class KlingConfigurationError(KlingError):
    """配置缺失或无效。"""


class KlingAPIError(KlingError):
    """可灵 API 返回业务错误码。"""

    # 不可重试的错误码：重试无意义，应立即中止
    # 1102: 余额不足；1101: 账号被封禁；1100: API Key 无效
    _NON_RETRYABLE_CODES = frozenset({1100, 1101, 1102})

    def __init__(self, code: int, message: str, request_id: str = ""):
        super().__init__(f"[{code}] {message} (request_id={request_id})")
        self.code = code
        self.request_id = request_id

    @property
    def is_non_retryable(self) -> bool:
        """True 表示此错误码重试无意义，应立即放弃整个任务。"""
        return self.code in self._NON_RETRYABLE_CODES


class KlingTaskError(KlingError):
    """任务生成失败或超时。"""


# --------------------------------------------------------------------------- #
# 配置读取
# --------------------------------------------------------------------------- #


def get_api_key() -> str:
    key = str(config.app.get("kling_api_key", "") or "").strip()
    if not key:
        env_key = os.environ.get("KLING_API_KEY", "").strip()
        if env_key:
            return env_key
        raise KlingConfigurationError(
            "kling_api_key is not set. "
            "Add it to config.toml or set the KLING_API_KEY environment variable."
        )
    return key


def get_base_url() -> str:
    return str(config.app.get("kling_base_url", DEFAULT_BASE_URL) or DEFAULT_BASE_URL).rstrip("/")


def get_model() -> str:
    return str(config.app.get("kling_model", DEFAULT_MODEL) or DEFAULT_MODEL)


def get_resolution(model: Optional[str] = None) -> str:
    """读取分辨率配置，并按模型能力做合法性校验。"""
    # codeflicker-fix: EDGE-Issue-007/6ynge3o2qt1tbrshncx8
    val = str(config.app.get("kling_resolution", DEFAULT_RESOLUTION) or DEFAULT_RESOLUTION)
    allowed = _allowed_resolutions(model or get_model())
    if val not in allowed:
        logger.warning(
            f"kling: unsupported resolution {val!r} for model {model!r}, "
            f"allowed={allowed}, falling back to {DEFAULT_RESOLUTION}"
        )
        return DEFAULT_RESOLUTION
    return val


def get_clip_duration(model: Optional[str] = None) -> int:
    """读取片段时长配置，并按模型能力做合法性校验。"""
    val = config.app.get("kling_clip_duration", DEFAULT_DURATION)
    try:
        d = int(val)
    except (TypeError, ValueError):
        return DEFAULT_DURATION
    allowed = _allowed_durations(model or get_model())
    if d in allowed:
        return d
    # 回退到模型支持的最接近默认值（优先 5s，否则取最小值）
    fallback = 5 if 5 in allowed else min(allowed)
    logger.warning(
        f"kling: unsupported duration {d}s for model {model!r}, "
        f"allowed={allowed}, falling back to {fallback}s"
    )
    return fallback


def get_aspect_ratio(video_aspect=None) -> str:
    """根据 VideoAspect 枚举值映射到可灵支持的宽高比。"""
    aspect_map = {
        "16:9": "16:9",
        "9:16": "9:16",
        "1:1": "1:1",
    }
    if video_aspect:
        aspect_value = getattr(video_aspect, "value", str(video_aspect))
        if aspect_value in aspect_map:
            return aspect_map[aspect_value]
    return str(config.app.get("kling_aspect_ratio", DEFAULT_ASPECT_RATIO) or DEFAULT_ASPECT_RATIO)


def is_enabled() -> bool:
    try:
        get_api_key()
        return True
    except KlingConfigurationError:
        return False


# --------------------------------------------------------------------------- #
# API 客户端
# --------------------------------------------------------------------------- #


class KlingClient:
    """可灵 API 薄封装，仅覆盖文生视频所需的接口。"""

    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
        )

    # ---------------------------------------------------------------------- #
    # 创建文生视频任务
    # ---------------------------------------------------------------------- #

    def create_text_to_video(
        self,
        prompt: str,
        model: str = DEFAULT_MODEL,
        resolution: str = DEFAULT_RESOLUTION,
        aspect_ratio: str = DEFAULT_ASPECT_RATIO,
        duration: int = DEFAULT_DURATION,
        external_task_id: Optional[str] = None,
    ) -> str:
        """
        提交文生视频任务，返回系统生成的任务 ID。

        :param prompt: 视频描述文本，最多 2500 字符。
        :param model: 模型名称，如 "kling-2.6"、"kling-3.0" 等。
        :param resolution: 清晰度，"720p" / "1080p"（kling-3.0 额外支持 "4k"）。
        :param aspect_ratio: 宽高比，"16:9" / "9:16" / "1:1"。
        :param duration: 视频时长（秒）。2.x 系列支持 5/10；3.x 系列支持 3~15。
        :param external_task_id: 自定义任务 ID，可选。
        :return: 系统任务 ID 字符串。
        """
        url = f"{self.base_url}/text-to-video/{model}"
        settings: dict = {
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "duration": duration,
        }
        # 仅 kling-3.0 支持 audio 字段；明确关闭，因为音频由本项目自行生成
        if model in _MODELS_WITH_AUDIO:
            settings["audio"] = "off"

        payload: dict = {"prompt": prompt[:2500], "settings": settings}
        if external_task_id:
            payload["options"] = {"external_task_id": external_task_id}

        resp = self._session.post(url, json=payload, timeout=DEFAULT_REQUEST_TIMEOUT)
        data = self._parse_response(resp)
        task_id = data.get("data", {}).get("id")
        if not task_id:
            raise KlingAPIError(0, "create_text_to_video returned no task id", "")
        return task_id

    # ---------------------------------------------------------------------- #
    # 查询任务状态
    # ---------------------------------------------------------------------- #

    def get_task(self, task_id: str) -> dict:
        """
        查询单个任务状态，返回任务数据字典。
        """
        url = f"{self.base_url}/tasks"
        resp = self._session.get(
            url,
            params={"task_ids": task_id},
            timeout=DEFAULT_REQUEST_TIMEOUT,
        )
        data = self._parse_response(resp)
        results = data.get("data", [])
        if not results:
            raise KlingAPIError(0, f"task {task_id} not found", "")
        return results[0]

    # ---------------------------------------------------------------------- #
    # 等待任务完成
    # ---------------------------------------------------------------------- #

    def wait_for_task(
        self,
        task_id: str,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        timeout: float = DEFAULT_TASK_TIMEOUT,
    ) -> dict:
        """
        轮询等待任务完成，返回成功的任务数据字典。
        超时或失败时抛出 KlingTaskError。
        """
        deadline = time.monotonic() + timeout
        while True:
            task = self.get_task(task_id)
            status = task.get("status", "")
            logger.debug(f"kling task {task_id} status: {status}")

            if status == "succeeded":
                return task
            if status == "failed":
                msg = task.get("message", "task failed with no message")
                raise KlingTaskError(f"kling task {task_id} failed: {msg}")

            if time.monotonic() >= deadline:
                raise KlingTaskError(
                    f"kling task {task_id} timed out after {timeout:.0f}s, "
                    f"last status: {status}"
                )

            time.sleep(poll_interval)

    # ---------------------------------------------------------------------- #
    # 内部工具
    # ---------------------------------------------------------------------- #

    @staticmethod
    def _parse_response(resp: requests.Response) -> dict:
        try:
            body = resp.json()
        except Exception:
            resp.raise_for_status()
            raise KlingAPIError(0, f"non-JSON response: {resp.text[:200]}", "")

        code = body.get("code", -1)
        request_id = body.get("request_id", "")
        if code != 0:
            raise KlingAPIError(code, body.get("message", "unknown error"), request_id)
        return body


# --------------------------------------------------------------------------- #
# 高层接口：按关键词列表生成视频并下载
# --------------------------------------------------------------------------- #


def generate_videos(
    terms: List[str],
    save_dir: str,
    video_aspect=None,
    clip_duration: Optional[int] = None,
) -> List[str]:
    """
    根据关键词列表调用可灵 API 分段生成视频，并下载到 save_dir。

    每个 term 对应一段视频。任务逐一提交后，可灵服务端异步并行处理；
    提交完成后再逐一等待结果并下载。
    成功下载的视频路径列表按 terms 顺序返回，失败的跳过（不中断整体流程）。

    :param terms: 视频描述词列表，每项对应一段场景。
    :param save_dir: 视频文件保存目录。
    :param video_aspect: VideoAspect 枚举，用于推断宽高比。
    :param clip_duration: 每段时长（秒），None 时读配置。
    :return: 本地视频文件路径列表。
    """
    api_key = get_api_key()
    client = KlingClient(api_key=api_key, base_url=get_base_url())

    model = get_model()
    resolution = get_resolution(model)
    aspect_ratio: str = get_aspect_ratio(video_aspect)

    # 时长：优先使用调用方传入值，并按当前模型能力校验
    if clip_duration is not None and clip_duration in _allowed_durations(model):
        duration = clip_duration
    else:
        duration = get_clip_duration(model)

    os.makedirs(save_dir, exist_ok=True)

    # ---- 第一阶段：逐一提交所有任务（可灵服务端异步并行处理）----
    # codeflicker-fix: EDGE-Issue-004/6ynge3o2qt1tbrshncx8
    submit_interval = float(config.app.get("kling_submit_interval", DEFAULT_SUBMIT_INTERVAL))
    submitted: List[tuple[str, str]] = []  # [(term, kling_task_id), ...]
    for idx, term in enumerate(terms):
        for attempt in range(1, MAX_GENERATE_ATTEMPTS + 1):
            try:
                logger.info(
                    f"kling: submitting task {idx + 1}/{len(terms)}, "
                    f"model={model}, term={term!r}, attempt={attempt}"
                )
                task_id = client.create_text_to_video(
                    prompt=term,
                    model=model,
                    resolution=resolution,
                    aspect_ratio=aspect_ratio,
                    duration=duration,
                )
                logger.info(f"kling: task submitted, task_id={task_id}")
                submitted.append((term, task_id))
                break
            except KlingAPIError as exc:
                logger.warning(f"kling: submit failed (attempt {attempt}): {exc}")
                if exc.is_non_retryable:
                    # 余额不足、账号封禁等不可恢复错误，继续重试没有意义，
                    # 立即终止整个任务并将错误上报给 task.py 的错误处理层。
                    logger.error(
                        f"kling: non-retryable error [{exc.code}], aborting all tasks: {exc}"
                    )
                    raise
                if attempt == MAX_GENERATE_ATTEMPTS:
                    logger.error(f"kling: giving up on term={term!r}")
            except KlingError as exc:
                logger.warning(f"kling: submit failed (attempt {attempt}): {exc}")
                if attempt == MAX_GENERATE_ATTEMPTS:
                    logger.error(f"kling: giving up on term={term!r}")
        # 每次提交后短暂等待，避免快速连续请求触发 API 限频
        if idx < len(terms) - 1:
            time.sleep(submit_interval)

    if not submitted:
        logger.error("kling: no tasks were submitted successfully")
        return []

    # ---- 第二阶段：等待并下载 ----
    video_paths: List[str] = []
    task_timeout = float(config.app.get("kling_task_timeout", DEFAULT_TASK_TIMEOUT))
    poll_interval = float(config.app.get("kling_poll_interval", DEFAULT_POLL_INTERVAL))

    for term, task_id in submitted:
        try:
            logger.info(f"kling: waiting for task_id={task_id}")
            task = client.wait_for_task(
                task_id,
                poll_interval=poll_interval,
                timeout=task_timeout,
            )
            video_url = _extract_video_url(task)
            if not video_url:
                logger.error(f"kling: task {task_id} succeeded but has no video URL")
                continue

            dest_path = os.path.join(save_dir, f"kling_{task_id}.mp4")
            _download_video(video_url, dest_path)
            logger.info(f"kling: downloaded to {dest_path}")
            video_paths.append(dest_path)

        except KlingTaskError as exc:
            logger.error(f"kling: task failed for term={term!r}: {exc}")
        except Exception as exc:
            logger.error(f"kling: unexpected error for task_id={task_id}: {exc}")

    logger.info(
        f"kling: generated {len(video_paths)}/{len(submitted)} videos successfully"
    )
    return video_paths


# --------------------------------------------------------------------------- #
# 内部工具函数
# --------------------------------------------------------------------------- #


def _extract_video_url(task: dict) -> Optional[str]:
    """从任务结果里提取第一个视频 URL。"""
    outputs = task.get("outputs") or []
    for output in outputs:
        if output.get("type") == "video":
            url = output.get("url") or output.get("watermark_url")
            if url:
                return url
    return None


def _download_video(url: str, dest_path: str, timeout: int = 120) -> None:
    """流式下载视频文件到 dest_path（原子写入，失败不留残留文件）。"""
    # codeflicker-fix: EDGE-Issue-001/6ynge3o2qt1tbrshncx8
    dest_dir = os.path.dirname(dest_path)
    os.makedirs(dest_dir, exist_ok=True)
    tmp_fd, tmp_path = tempfile.mkstemp(dir=dest_dir, suffix=".tmp")
    try:
        with requests.get(url, stream=True, timeout=timeout) as resp:
            resp.raise_for_status()
            with os.fdopen(tmp_fd, "wb") as f:
                tmp_fd = -1  # fdopen 接管后置为哨兵，防止 finally 重复关闭
                total_written = 0
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
                        total_written += len(chunk)
            # 校验 Content-Length（若响应头提供）
            # codeflicker-fix: EDGE-Issue-005/6ynge3o2qt1tbrshncx8
            content_length = resp.headers.get("Content-Length")
            if content_length and total_written < int(content_length):
                raise IOError(
                    f"incomplete download: wrote {total_written} bytes, "
                    f"expected {content_length}"
                )
        os.replace(tmp_path, dest_path)
        tmp_path = ""  # 替换成功后清空路径，防止 finally 误删目标文件
    finally:
        if tmp_fd != -1:
            with contextlib.suppress(OSError):
                os.close(tmp_fd)
        if tmp_path:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
