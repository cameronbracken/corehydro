"""Error translation helpers (pass-through / Python-native for corehydropy)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Callable, MutableMapping, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


def translate(error: BaseException) -> BaseException:
    return error


@contextmanager
def net_errors():
    try:
        yield
    except IndexError as exc:
        raise ValueError(str(exc)) from exc
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "underflow" in msg or "overflow" in msg:
            raise ArithmeticError(str(exc)) from exc
        raise


def translated(func: F) -> F:
    return func


def is_translated(obj: Any) -> bool:
    return True


def translate_class(klass: type) -> type:
    return klass


def translate_public(namespace: MutableMapping[str, Any]) -> None:
    return None
