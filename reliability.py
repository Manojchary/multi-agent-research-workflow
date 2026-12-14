"""Timeouts, retry classification, and typed boundary failures."""
import asyncio, functools, random, time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Callable, TypeVar

T = TypeVar("T")
class WorkflowError(Exception): pass
class ModelOutputError(WorkflowError): pass
class ExternalCallError(WorkflowError):
    def __init__(self, message: str, code: str = "external_error", retryable: bool = False):
        super().__init__(message); self.code = code; self.retryable = retryable

def classify_error(exc: Exception) -> tuple[bool, str]:
    status = getattr(exc, "status_code", getattr(exc, "code", None))
    if isinstance(exc, (TimeoutError, FutureTimeout, asyncio.TimeoutError)):
        return True, "timeout"
    if callable(status):
        try: status = status()
        except Exception: status = None
    try: status = int(status)
    except (TypeError, ValueError): status = None
    if status in (401, 403): return False, f"http_{status}"
    if status == 400: return False, "http_400"
    if status == 429: return True, "http_429"
    if status is not None and 500 <= status <= 599: return True, f"http_{status}"
    return False, "external_error"

def backoff_delay(attempt: int, base: float = 0.25, cap: float = 8.0, jitter: float | None = None) -> float:
    if attempt < 0: raise ValueError("attempt must be non-negative")
    raw = min(cap, base * (2 ** attempt))
    return raw * (random.uniform(0.5, 1.5) if jitter is None else max(0.0, min(2.0, jitter)))

def retry_call(fn: Callable[[], T], retries: int = 2, *, sleep: Callable[[float], None] = time.sleep,
               random_source: Callable[[], float] = random.random) -> T:
    for attempt in range(retries + 1):
        try: return fn()
        except Exception as exc:
            retryable, code = classify_error(exc)
            if not retryable or attempt >= retries:
                raise ExternalCallError(str(exc), code, retryable) from exc
            delay = min(8.0, 0.25 * (2 ** attempt)) * (0.5 + random_source())
            sleep(delay)
    raise AssertionError("unreachable")

def call_with_timeout(fn: Callable[[], T], timeout_seconds: float) -> T:
    if timeout_seconds <= 0: raise ValueError("timeout must be positive")
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(fn)
    try: return future.result(timeout=timeout_seconds)
    except FutureTimeout as exc:
        future.cancel()
        raise TimeoutError(f"call exceeded {timeout_seconds:g}s") from exc
    finally: pool.shutdown(wait=False, cancel_futures=True)

def validate_with_retry(parser: Callable[[str], T], generate: Callable[[str], str], prompt: str) -> T:
    """Generate and validate once more with the precise error in the repair prompt."""
    error = None
    for attempt in range(2):
        raw = generate(prompt if attempt == 0 else f"{prompt}\nValidation error: {error}")
        try: return parser(raw)
        except Exception as exc: error = str(exc)
    raise ModelOutputError(f"Model output failed validation after one repair: {error}")
