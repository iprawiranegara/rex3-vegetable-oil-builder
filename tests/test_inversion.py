import types

import numpy as np

from rex3_vegetable_oil_builder.inversion import managed_cupy_inverse_provider


class _FakeArray:
    def __init__(self, value: np.ndarray, events: list[str], label: str) -> None:
        self.value = np.asarray(value, dtype=float)
        self.events = events
        self.label = label

    def __sub__(self, other: "_FakeArray") -> "_FakeArray":
        return _FakeArray(self.value - other.value, self.events, "temporary")

    def __del__(self) -> None:  # pragma: no cover - exercised by CPython cleanup
        self.events.append(f"delete:{self.label}")


class _FakeMemoryPool:
    def __init__(self, events: list[str]) -> None:
        self.events = events

    def malloc(self, *_args: object, **_kwargs: object) -> object:
        return object()

    def free_all_blocks(self) -> None:
        self.events.append("free_pool")


def test_managed_cupy_cleanup_restores_allocator_before_freeing_pool(monkeypatch) -> None:
    events: list[str] = []
    previous_allocator = object()

    class FakeNullStream:
        def synchronize(self) -> None:
            events.append("synchronize")

    class FakeStream:
        null = FakeNullStream()

    class FakeCuda:
        Stream = FakeStream
        malloc_managed = object()

        @staticmethod
        def get_allocator() -> object:
            events.append("get_allocator")
            return previous_allocator

        @staticmethod
        def set_allocator(allocator: object) -> None:
            events.append(
                "restore_allocator" if allocator is previous_allocator else "set_managed_allocator"
            )

        def MemoryPool(self, _allocator: object) -> _FakeMemoryPool:
            events.append("create_pool")
            return _FakeMemoryPool(events)

    class FakeLinalg:
        @staticmethod
        def inv(value: _FakeArray) -> _FakeArray:
            events.append("inverse")
            return _FakeArray(np.linalg.inv(value.value), events, "inverse_result")

    def fake_eye(size: int, *, dtype: object) -> _FakeArray:
        events.append("eye")
        return _FakeArray(np.eye(size, dtype=dtype), events, "identity")

    def fake_asarray(value: np.ndarray) -> _FakeArray:
        events.append("asarray")
        return _FakeArray(value, events, "input")

    def fake_asnumpy(value: _FakeArray) -> np.ndarray:
        events.append("asnumpy")
        return np.array(value.value, copy=True)

    fake_cupy = types.SimpleNamespace(
        cuda=FakeCuda(),
        eye=fake_eye,
        asarray=fake_asarray,
        asnumpy=fake_asnumpy,
        linalg=FakeLinalg(),
        float64=np.float64,
    )
    monkeypatch.setitem(__import__("sys").modules, "cupy", fake_cupy)

    result = managed_cupy_inverse_provider(np.zeros((1, 1)), np.zeros((1, 1)))

    assert result.backend == "cupy-managed"
    restore_index = events.index("restore_allocator")
    free_index = events.index("free_pool")
    assert restore_index < free_index
    delete_indices = [index for index, event in enumerate(events) if event.startswith("delete:")]
    assert delete_indices
    assert max(delete_indices) < restore_index
    synchronize_indices = [index for index, event in enumerate(events) if event == "synchronize"]
    assert synchronize_indices
    assert max(synchronize_indices) < restore_index
