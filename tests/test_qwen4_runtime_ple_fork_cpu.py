"""Host-only real-fork regressions for the vendored runtime PLE reader."""

import ast
import ctypes
import json
import logging
import math
import mmap
import os
import select
import signal
import struct
import tempfile
import threading
import time
import types
import unittest
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError
from pathlib import Path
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
                or node.name in {"_SafeTensorMMap", "DiskBackedShardedEmbedding"}
            )
            or isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name)
                and (t.id.startswith("_PLE_") or t.id == "_ple_gather")
                and t.id not in {"_PLE_RUNTIME_MODEL_PATH", "_PLE_RUNTIME_MODE"}
                for t in node.targets
            )
            or isinstance(node, ast.If)
            and "register_at_fork" in ast.unparse(node.test)
        ):
            selected.append(node)
    namespace = dict(
        ctypes=ctypes,
        os=os,
        Lock=threading.Lock,
        RLock=threading.RLock,
        ThreadPoolExecutor=ThreadPoolExecutor,
        Path=Path,
        struct=struct,
        json=json,
        mmap=mmap,
        np=np,
        math=math,
        time=time,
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
    NS["_ple_gather"] is None, "requires the native custom kernels"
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

    def test_selected_rows_own_storage_after_reader_close(self):
        for indices in ([], [3], [7, 2, 7, 0]):
            with self.subTest(indices=indices):
                copied, dtype = self.reader.rows_np("weight", indices)
                self.assertEqual(dtype, "F32")
                self.assertTrue(copied.flags.owndata)
                np.testing.assert_array_equal(copied, self.values[indices])
                if indices:
                    copied[0, 0] = -1
                    np.testing.assert_array_equal(
                        self.reader.rows_np("weight", indices)[0], self.values[indices]
                    )
        copied, _ = self.reader.rows_np("weight", [7, 2, 7, 0])
        self.reader.close()
        np.testing.assert_array_equal(copied, self.values[[7, 2, 7, 0]])

    def test_page_prefetch_reads_only_unseen_pages_once(self):
        page_size = NS["_PLE_PAGE_SIZE"]
        pages = np.arange(5)
        self.reader._seen_pages = bytearray([1, 0, 0, 1, 0])
        native = NS["_ple_gather"]
        touched = []

        def touch_pages(fd, fresh, size):
            touched.append(fresh.tolist())
            native.touch_pages(fd, fresh, size)

        gather = types.SimpleNamespace(touch_pages=touch_pages)
        with patch.dict(NS, {"_ple_gather": gather}):
            self.assertFalse(self.reader._prefetch_missing_pages(pages, 0, page_size))
            self.assertTrue(self.reader._prefetch_missing_pages(pages, 0, page_size))
        self.assertEqual(touched, [[1, 2, 4]])
        self.assertEqual(self.reader._seen_pages, bytes([1]) * len(pages))

    def test_failed_page_batch_leaves_pages_unmarked(self):
        pages = np.arange(8)
        self.reader._seen_pages = bytearray(len(pages))

        def touch_pages(fd, fresh, size):
            raise OSError("injected batch failure")

        gather = types.SimpleNamespace(touch_pages=touch_pages)
        with (
            patch.dict(NS, {"_ple_gather": gather}),
            self.assertRaisesRegex(OSError, "injected batch failure"),
        ):
            self.reader._prefetch_missing_pages(pages, 0, NS["_PLE_PAGE_SIZE"])
        self.assertFalse(any(self.reader._seen_pages))

    def test_native_row_reads_match_the_file(self):
        row_bytes = 166
        table = np.random.default_rng(0).integers(
            0, 256, size=(4096, row_bytes), dtype=np.uint8
        )
        path = Path(self.temp.name) / "table.bin"
        path.write_bytes(b"h" * 100 + table.tobytes())
        # Duplicates, unsorted ids, gaps over 64 KiB and runs past 256 rows.
        rows = np.concatenate(
            (np.arange(600, 0, -2), [4095, 7, 7, 2000, 3000, 3001, 0])
        ).astype(np.int64)
        dest = np.zeros((2 * rows.size, row_bytes), dtype=np.uint8)
        positions = np.random.default_rng(1).permutation(dest.shape[0])
        with path.open("rb") as file:
            fd = file.fileno()
            jobs = [
                (fd, 100, row_bytes, rows, positions[start::2].copy(), dest)
                for start in (0, 1)
            ]
            NS["_ple_gather"].read_rows(jobs)
            for _, _, _, job_rows, job_positions, _ in jobs:
                np.testing.assert_array_equal(dest[job_positions], table[job_rows])
            past_end = np.array([4096], dtype=np.int64)
            with self.assertRaisesRegex(OSError, "short read"):
                NS["_ple_gather"].read_rows(
                    [(fd, 100, row_bytes, past_end, np.array([0]), dest)]
                )

    def embedding(self):
        e = object.__new__(NS["DiskBackedShardedEmbedding"])
        e._owner_pid = os.getpid()
        e._prefetch_lock = threading.Lock()
        e._prefetch_closed = False
        e._pending = {b"pending": (None, Future())}
        e._prefetch_executor = ThreadPoolExecutor(max_workers=1)
        e._readers = {"rows": self.reader}
        e._tensor_readers = {"weight": self.reader}
        e._shard_specs = {}
        return e

    def test_inherited_locks_future_reject_before_mlx_and_child_close(self):
        e = self.embedding()
        future = e._pending[b"pending"][1]
        e._prefetch_lock.acquire()
        self.reader._resource_lock.acquire()

        def child():
            # Negative controls demonstrate the inherited hazards are real.
            self.assertFalse(e._prefetch_lock.acquire(timeout=0.03))
            with self.assertRaises(TimeoutError):
                future.result(timeout=0.03)
            for call in (
                lambda: e.prefetch(object()),
                lambda: e(object()),
                lambda: self.reader.rows_np("weight", [0]),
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
            self.reader._resource_lock.release()
            e._prefetch_lock.release()
        np.testing.assert_array_equal(
            self.reader.rows_np("weight", [2])[0], self.values[[2]]
        )
        e.close()

    def test_initialized_global_pool_cannot_be_used_by_new_child_reader(self):
        NS["_ple_gather"].touch_pages(
            self.reader._file.fileno(), np.arange(1), NS["_PLE_PAGE_SIZE"]
        )

        def child():
            with self.assertRaisesRegex(RuntimeError, "after fork"):
                NS["_SafeTensorMMap"](self.path)
            # Grandchildren also see a fresh cleanup mutex (callbacks resolve globals).
            fork_check(lambda: self.reader.close())

        fork_check(child)
        np.testing.assert_array_equal(
            self.reader.rows_np("weight", np.arange(16))[0], self.values
        )

    def test_close_waits_for_active_reader_without_blocking_other_reader(self):
        entered, release, closed = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        original = self.reader._rows_np_owned

        def slow(*args):
            entered.set()
            self.assertTrue(release.wait(2))
            return original(*args)

        self.reader._rows_np_owned = slow
        worker = threading.Thread(target=lambda: self.reader.rows_np("weight", [0]))
        worker.start()
        self.assertTrue(entered.wait(1))
        closer = threading.Thread(target=lambda: (self.reader.close(), closed.set()))
        closer.start()
        try:
            self.assertFalse(closed.wait(0.03))
            other = NS["_SafeTensorMMap"](self.path)
            np.testing.assert_array_equal(
                other.rows_np("weight", [1])[0], self.values[[1]]
            )
            other.close()
        finally:
            release.set()
            worker.join(2)
            closer.join(2)
        self.assertTrue(closed.is_set())
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.reader.rows_np("weight", [0])

    def test_exported_view_close_retry_and_descriptor_reuse(self):
        view = memoryview(self.reader._mapping)
        with self.assertRaises(BufferError):
            self.reader.close()
        self.assertIsNone(self.reader._file)
        self.assertIsNotNone(self.reader._mapping)
        with self.path.open("rb") as replacement:
            view.release()
            self.reader.close()
            self.reader.close()
            self.assertEqual(len(replacement.read(8)), 8)

    def test_child_exported_view_close_retry_does_not_close_reused_fd(self):
        e = self.embedding()
        view = memoryview(self.reader._mapping)

        def child():
            with self.assertRaises(BufferError):
                e.close()
            self.assertIsNone(self.reader._file)
            with self.path.open("rb") as replacement:
                view.release()
                e.close()
                e.close()
                self.assertEqual(len(replacement.read(8)), 8)

        try:
            fork_check(child)
        finally:
            view.release()
        np.testing.assert_array_equal(
            self.reader.rows_np("weight", [4])[0], self.values[[4]]
        )
        e.close()

    def test_resource_lock_allows_same_thread_fork_reentry(self):
        def child():
            with NS["_PLE_RESOURCE_LOCK"]:
                fork_check(lambda: self.reader.close())

        fork_check(child)
        np.testing.assert_array_equal(
            self.reader.rows_np("weight", [3])[0], self.values[[3]]
        )

    def test_failed_page_read_finishes_before_close_and_reraises(self):
        entered, release, finished, closed = (threading.Event() for _ in range(4))
        errors = []

        def touch_pages(fd, pages, size):
            entered.set()
            if not release.wait(2):
                raise AssertionError("page read not released")
            raise OSError("injected page failure")

        original = self.reader._rows_np_owned

        def read_pages(*args):
            self.reader._prefetch_missing_pages(
                np.array([0, 1]), 0, NS["_PLE_PAGE_SIZE"]
            )
            return original(*args)

        self.reader._rows_np_owned = read_pages
        self.reader._seen_pages = bytearray(2)

        def read():
            try:
                self.reader.rows_np("weight", [0])
            except BaseException as exc:
                errors.append(exc)
            finally:
                finished.set()

        worker = threading.Thread(target=read)
        closer = threading.Thread(target=lambda: (self.reader.close(), closed.set()))
        gather = types.SimpleNamespace(touch_pages=touch_pages)
        try:
            with patch.dict(NS, {"_ple_gather": gather}):
                worker.start()
                self.assertTrue(entered.wait(1))
                closer.start()
                self.assertFalse(finished.wait(0.03))
                self.assertFalse(closed.is_set())
                release.set()
                worker.join(2)
                closer.join(2)
            self.assertTrue(finished.is_set())
            self.assertTrue(closed.is_set())
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], OSError)
            self.assertEqual(str(errors[0]), "injected page failure")
            self.assertFalse(any(self.reader._seen_pages))
        finally:
            release.set()
            worker.join(2)
            if closer.ident is not None:
                closer.join(2)

    def test_constructor_failure_closes_file(self):
        bad = Path(self.temp.name) / "bad.safetensors"
        bad.write_bytes(b"no")
        with self.assertRaises(struct.error):
            NS["_SafeTensorMMap"](bad)

    def test_batched_assemble_drains_peer_reads_before_close_and_unmarks_pages(self):
        path2 = Path(self.temp.name) / "rows2.safetensors"
        values2 = (np.arange(64, dtype=np.float32) + 100.0).reshape(16, 4)
        header2 = json.dumps(
            {
                "weight2": {
                    "shape": [16, 4],
                    "dtype": "F32",
                    "data_offsets": [0, values2.nbytes],
                }
            }
        ).encode()
        path2.write_bytes(struct.pack("<Q", len(header2)) + header2 + values2.tobytes())
        reader2 = NS["_SafeTensorMMap"](path2)
        e = self.embedding()
        e._readers = {"a": self.reader, "b": reader2}
        e._tensor_readers = {"weight": self.reader, "weight2": reader2}
        e._shard_specs = {
            0: ("weight", None, None, None, None),
            1: ("weight2", None, None, None, None),
        }
        e.shard_offsets = (0, 16, 32)

        entered, release, finished, closed = (threading.Event() for _ in range(4))
        fds = [self.reader._file.fileno(), reader2._file.fileno()]
        read_fds = []
        errors = []

        def read_rows(jobs):
            read_fds.extend(job[0] for job in jobs)
            entered.set()
            if not release.wait(2):
                raise AssertionError("row reads not released")
            raise OSError("injected batched shard failure")

        host = np.array(list(range(10)) + list(range(16, 26)), dtype=np.int64)
        plan = e._plan(host)

        def run():
            try:
                e._assemble(host, plan)
            except OSError as exc:
                errors.append(exc)
            finally:
                finished.set()

        worker = threading.Thread(target=run)
        closer = threading.Thread(target=lambda: (reader2.close(), closed.set()))
        gather = types.SimpleNamespace(read_rows=read_rows)
        try:
            with patch.dict(NS, {"_ple_gather": gather}):
                worker.start()
                self.assertTrue(entered.wait(1))
                closer.start()
                self.assertFalse(finished.wait(0.03))
                self.assertFalse(closed.is_set())
                release.set()
                worker.join(2)
                closer.join(2)
            self.assertTrue(finished.is_set())
            self.assertTrue(closed.is_set())
            self.assertEqual(read_fds, fds)
            self.assertEqual(len(errors), 1)
            self.assertIsInstance(errors[0], OSError)
            self.assertEqual(str(errors[0]), "injected batched shard failure")
            self.assertFalse(any(self.reader._seen_pages))
            self.assertFalse(any(reader2._seen_pages))
        finally:
            release.set()
            worker.join(2)
            if closer.ident is not None:
                closer.join(2)
            reader2.close()
            e._readers.clear()
            e.close()

    def test_batched_assemble_rearms_seen_pages_after_a_slow_warm_gather(self):
        e = self.embedding()
        e._shard_specs = {
            0: ("weight", None, None, None, None),
            1: ("weight", None, None, None, None),
        }
        e.shard_offsets = (0, 16, 32)
        host = np.array(list(range(10)) + list(range(16, 26)), dtype=np.int64)
        e._assemble(host, e._plan(host))
        ticks = iter([0.0, 1.0] * 2)
        slow = types.SimpleNamespace(
            perf_counter=lambda: next(ticks), monotonic=time.monotonic
        )
        with patch.dict(NS, {"time": slow}):
            buffers = e._assemble(host, e._plan(host))
        np.testing.assert_array_equal(buffers[0], self.values[host % 16])
        self.assertEqual(self.reader._rearm_count, 1)
        e._readers.clear()
        e.close()


if __name__ == "__main__":
    unittest.main()
