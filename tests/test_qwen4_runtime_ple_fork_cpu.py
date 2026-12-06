"""Host-only real-fork regressions for the vendored runtime PLE reader."""

import ast
import json
import logging
import math
import os
import select
import signal
import struct
import tempfile
import threading
import types
import unittest
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from pathlib import Path
from typing import NamedTuple
from unittest.mock import patch

import numpy as np

from omlx.custom_kernels.quant_matmul.fast import _ext

SOURCE = (
    Path(__file__).resolve().parents[1]
    / "omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py"
)


class NoMLX:
    def __getattr__(self, name):
        raise AssertionError("MLX touched: " + name)


def load_runtime():
    tree = ast.parse(SOURCE.read_text())
    selected = []
    for node in tree.body:
        if (
            isinstance(node, (ast.FunctionDef, ast.ClassDef))
            and (
                node.name.startswith("_ple_")
                or node.name in {"_SafeTensorMMap", "_NativeRows", "DiskBackedShardedEmbedding"}
            )
            or isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name)
                and (t.id.startswith("_PLE_") or t.id == "_ple_rows")
                and t.id not in {"_PLE_RUNTIME_MODEL_PATH", "_PLE_RUNTIME_MODE"}
                for t in node.targets
            )
            or isinstance(node, ast.If)
            and "register_at_fork" in ast.unparse(node.test)
        ):
            selected.append(node)
    namespace = dict(
        os=os,
        Lock=threading.Lock,
        RLock=threading.RLock,
        ThreadPoolExecutor=ThreadPoolExecutor,
        Path=Path,
        struct=struct,
        json=json,
        np=np,
        math=math,
        NamedTuple=NamedTuple,
        _quant_ext=_ext,
        register_ple_resource=lambda *a, **k: None,
        logger=logging.getLogger(__name__),
        mx=NoMLX(),
        nn=types.SimpleNamespace(Module=object),
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            )
        ]
        + selected,
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    return namespace


NS = load_runtime()
requires_native_ple = unittest.skipIf(
    NS["_ple_rows"] is None, "requires the native custom kernels"
)


def fork_check(callback, timeout=3):
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        try:
            callback()
            result = b"ok"
        except BaseException as exc:
            result = repr(exc).encode()
        os.write(write_fd, result)
        os._exit(0)
    os.close(write_fd)
    try:
        if not select.select([read_fd], [], [], timeout)[0]:
            os.kill(pid, signal.SIGKILL)
            raise AssertionError("fork child timed out")
        result = os.read(read_fd, 8192)
        if result != b"ok":
            raise AssertionError(result.decode())
    finally:
        os.close(read_fd)
        os.waitpid(pid, 0)


@requires_native_ple
class RuntimePLEForkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "rows.safetensors"
        self.values = np.arange(64, dtype=np.float32).reshape(16, 4)
        header = json.dumps(
            {
                "weight": {
                    "shape": [16, 4],
                    "dtype": "F32",
                    "data_offsets": [0, self.values.nbytes],
                }
            }
        ).encode()
        self.path.write_bytes(
            struct.pack("<Q", len(header)) + header + self.values.tobytes()
        )
        self.reader = NS["_SafeTensorMMap"](self.path)

    def tearDown(self):
        self.reader.close()
        self.temp.cleanup()

    def test_assembled_rows_own_storage_after_reader_close(self):
        e = self.embedding()
        for indices in ([3], [7, 2, 7, 0]):
            with self.subTest(indices=indices):
                copied = self.assemble(e, indices)
                np.testing.assert_array_equal(copied, self.values[indices])
                copied[0, 0] = -1
                np.testing.assert_array_equal(
                    self.assemble(e, indices), self.values[indices]
                )
        copied = self.assemble(e, [7, 2, 7, 0])
        e.close()
        np.testing.assert_array_equal(copied, self.values[[7, 2, 7, 0]])

    def embedding(self):
        e = object.__new__(NS["DiskBackedShardedEmbedding"])
        e._owner_pid = os.getpid()
        e._prefetch_lock = threading.Lock()
        e._prefetch_closed = False
        e._pending = {b"pending": (None, Future())}
        e._prefetch_executor = ThreadPoolExecutor(max_workers=1)
        e._readers = {"rows": self.reader}
        e._tensor_readers = {"weight": self.reader}
        e._shard_specs = {0: ("weight", None, None, None, None)}
        e.shard_sizes = (16,)
        e.shard_offsets = (0, 16)
        return e

    def assemble(self, e, indices):
        host = np.array(indices, dtype=np.int64)
        return e._assemble_rows(host, e._plan(host))[0]

    def test_inherited_locks_future_reject_before_mlx_and_child_close(self):
        e = self.embedding()
        future = e._pending[b"pending"][1]
        e._prefetch_lock.acquire()

        def child():
            # Negative controls demonstrate the inherited hazards are real.
            self.assertFalse(e._prefetch_lock.acquire(timeout=0.03))
            with self.assertRaises(TimeoutError):
                future.result(timeout=0.03)
            for call in (
                lambda: e.prefetch(object()),
                lambda: e(object()),
                lambda: self.reader.tensor_shape("weight"),
                lambda: NS["_SafeTensorMMap"](self.path),
                lambda: NS["DiskBackedShardedEmbedding"]("", "", (16,), 4),
            ):
                with self.assertRaisesRegex(RuntimeError, "after fork"):
                    call()
            errors = []

            def close():
                try:
                    e.close()
                    self.reader.close()
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=close) for _ in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(0.5)
            self.assertFalse(any(thread.is_alive() for thread in threads))
            self.assertEqual(errors, [])
            e.close()

        try:
            fork_check(child)
        finally:
            e._prefetch_lock.release()
        np.testing.assert_array_equal(self.assemble(e, [2]), self.values[[2]])
        e.close()

    def test_new_reader_is_rejected_in_child(self):
        def child():
            with self.assertRaisesRegex(RuntimeError, "after fork"):
                NS["_SafeTensorMMap"](self.path)
            # Grandchildren also see a fresh cleanup mutex (callbacks resolve globals).
            fork_check(lambda: self.reader.close())

        fork_check(child)
        np.testing.assert_array_equal(
            self.assemble(self.embedding(), range(16)), self.values
        )

    def test_close_during_a_native_read_keeps_its_mapping_until_it_returns(self):
        e = self.embedding()
        entered, release = threading.Event(), threading.Event()
        native = NS["_ple_rows"]
        result = {}

        def read(*args):
            entered.set()
            release.wait(2)
            native.read(*args)

        with patch.dict(NS, {"_ple_rows": types.SimpleNamespace(read=read)}):
            worker = threading.Thread(
                target=lambda: result.update(rows=self.assemble(e, [5, 1]))
            )
            worker.start()
            try:
                self.assertTrue(entered.wait(1))
                self.reader.close()
                self.assertIsNone(self.reader._native)
            finally:
                release.set()
                worker.join(2)
        np.testing.assert_array_equal(result["rows"], self.values[[5, 1]])

    def test_resource_lock_allows_same_thread_fork_reentry(self):
        def child():
            with NS["_PLE_RESOURCE_LOCK"]:
                fork_check(lambda: self.reader.close())

        fork_check(child)
        np.testing.assert_array_equal(
            self.assemble(self.embedding(), [3]), self.values[[3]]
        )

    def test_native_read_rejects_a_mapping_opened_before_fork(self):
        outputs = [np.empty((1, 16), dtype=np.uint8)]
        args = (
            [self.reader._native],
            np.zeros((1, 1), dtype=np.int32),
            np.array([[self.reader._data_start + 16]], dtype=np.int64),
            outputs,
        )
        NS["_ple_rows"].read(*args)
        np.testing.assert_array_equal(outputs[0].view(np.float32), self.values[[1]])
        fork_check(
            lambda: self.assertRaisesRegex(
                RuntimeError, "before fork", NS["_ple_rows"].read, *args
            )
        )

    def test_truncated_shard_is_rejected_at_load(self):
        # The embedding loads through _native_rows -> tensor_rows, so the
        # reader's tensor_rows is the first call that checks the file size.
        os.truncate(self.path, self.path.stat().st_size - 100)
        truncated = NS["_SafeTensorMMap"](self.path)
        self.addCleanup(truncated.close)
        with self.assertRaisesRegex(ValueError, "Truncated"):
            truncated.tensor_rows("weight")

    def test_constructor_failure_closes_file(self):
        bad = Path(self.temp.name) / "bad.safetensors"
        bad.write_bytes(b"no")
        with self.assertRaises(struct.error):
            NS["_SafeTensorMMap"](bad)


if __name__ == "__main__":
    unittest.main()
