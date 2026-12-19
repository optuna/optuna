import gc
import weakref

import pytest

from optuna._imports import try_import


def test_try_import_is_successful() -> None:
    with try_import() as imports:
        pass
    assert imports.is_successful()
    imports.check()


def test_try_import_is_successful_other_error() -> None:
    with pytest.raises(NotImplementedError):
        with try_import() as imports:
            raise NotImplementedError
    assert imports.is_successful()  # No imports failed so `imports` is successful.
    imports.check()


def test_try_import_not_successful() -> None:
    with try_import() as imports:
        raise ImportError
    assert not imports.is_successful()
    with pytest.raises(ImportError):
        imports.check()

    with try_import() as imports:
        raise SyntaxError
    assert not imports.is_successful()
    with pytest.raises(ImportError):
        imports.check()


@pytest.mark.parametrize("error_type", [ImportError, SyntaxError])
def test_try_import_does_not_retain_caller_locals(error_type: type[Exception]) -> None:
    imports = try_import()

    def load() -> set[int]:
        with imports:
            raise error_type("optional dependency")
        # The caller may allocate a large object even after the failed import.
        resource: set[int] = set()
        return resource

    resource = load()
    ref = weakref.ref(resource)
    del resource
    gc.collect()

    assert ref() is None
    with pytest.raises(ImportError, match="optional dependency") as exc_info:
        imports.check()
    assert isinstance(exc_info.value.__cause__, error_type)
