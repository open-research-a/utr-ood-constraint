"""Performance profiling utilities for debug mode."""
import time
from contextlib import contextmanager
from functools import wraps
from typing import Callable, TypeVar, Any, Optional

# Global flag controlled by config
_DEBUG_MODE = False

def set_debug_mode(enabled: bool) -> None:
    """Enable or disable debug mode."""
    global _DEBUG_MODE
    _DEBUG_MODE = enabled

def is_debug_mode() -> bool:
    """Check if debug mode is enabled."""
    return _DEBUG_MODE


# Type variable for decorator
F = TypeVar('F', bound=Callable[..., Any])


def profile_method(name=None):
    # type: (Optional[str]) -> Callable[[F], F]
    """
    Decorator to profile method execution time in debug mode.

    Args:
        name: Optional custom name for logging. If None, uses function name.

    Usage:
        @profile_method("Translation prediction")
        def predict_translation(self, seqs):
            ...
    """
    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*args, **kwargs):
            if not _DEBUG_MODE:
                return func(*args, **kwargs)

            method_name = name or func.__name__
            start = time.time()
            result = func(*args, **kwargs)
            elapsed = time.time() - start
            print(f"  [PROFILE] {method_name}: {elapsed:.3f}s")
            return result
        return wrapper
    return decorator


@contextmanager
def profile_section(name, count=None):
    # type: (str, Optional[int]) -> None
    """
    Context manager to profile a code section in debug mode.

    Args:
        name: Section name for logging
        count: Optional count (e.g., number of items processed)

    Usage:
        with profile_section("ViennaRNA evaluation", count=256):
            # your code here
            pass
    """
    if not _DEBUG_MODE:
        yield
        return

    start = time.time()
    yield
    elapsed = time.time() - start

    if count is not None:
        per_item = elapsed / count if count > 0 else 0
        print(f"  [PROFILE] {name}: {elapsed:.3f}s total, {per_item:.3f}s per item (n={count})")
    else:
        print(f"  [PROFILE] {name}: {elapsed:.3f}s")


class PerformanceTracker:
    """Track performance statistics across multiple calls."""

    def __init__(self, name: str):
        self.name = name
        self.total_time = 0.0
        self.call_count = 0
        self.item_count = 0

    @contextmanager
    def track(self, count: int = 1):
        """Track a single execution."""
        if not _DEBUG_MODE:
            yield
            return

        start = time.time()
        yield
        elapsed = time.time() - start

        self.total_time += elapsed
        self.call_count += 1
        self.item_count += count

    def report(self):
        """Print accumulated statistics."""
        if not _DEBUG_MODE or self.call_count == 0:
            return

        avg_time = self.total_time / self.call_count
        per_item = self.total_time / self.item_count if self.item_count > 0 else 0

        print(f"  [PROFILE SUMMARY] {self.name}:")
        print(f"    Total time: {self.total_time:.3f}s")
        print(f"    Calls: {self.call_count}, Items: {self.item_count}")
        print(f"    Avg per call: {avg_time:.3f}s, Avg per item: {per_item:.3f}s")

    def reset(self):
        """Reset statistics."""
        self.total_time = 0.0
        self.call_count = 0
        self.item_count = 0
