"""Unit tests for the pure-python helpers in `sglang.srt.utils.common`."""

import argparse
import asyncio
import io
import os
import pickle
import tempfile
import unittest
from pathlib import Path

import torch

from sglang.srt.utils.common import (
    ConcurrentCounter,
    EmptyContextManager,
    LazyValue,
    MultiprocessingSerializer,
    Withable,
    add_prefix,
    calc_diff,
    cdiv,
    ceil_align,
    ceil_div,
    check_pkg_version_at_least,
    dynamic_import,
    empty_context,
    flatten_nested_list,
    format_tcp_address,
    get_bool_env_var,
    get_extend_input_len_swa_limit,
    get_float_env_var,
    get_int_env_var,
    get_num_new_pages,
    is_remote_url,
    is_valid_ipv6_address,
    json_list_type,
    load_json_config,
    lru_cache_frozenset,
    maybe_wrap_ipv6_address,
    next_power_of_2,
    nullable_str,
    parse_connector_type,
    random_uuid,
    retry,
    round_up,
    temp_attr_context,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="default")


class TestIntegerMath(unittest.TestCase):
    def test_cdiv(self):
        self.assertEqual(cdiv(0, 4), 0)
        self.assertEqual(cdiv(1, 4), 1)
        self.assertEqual(cdiv(4, 4), 1)
        self.assertEqual(cdiv(5, 4), 2)
        self.assertEqual(cdiv(-5, 4), -1)

    def test_ceil_div_matches_cdiv(self):
        for x in range(0, 20):
            for y in range(1, 6):
                self.assertEqual(ceil_div(x, y), cdiv(x, y), f"{x}/{y}")

    def test_ceil_align(self):
        self.assertEqual(ceil_align(0, 8), 0)
        self.assertEqual(ceil_align(1, 8), 8)
        self.assertEqual(ceil_align(8, 8), 8)
        self.assertEqual(ceil_align(9, 8), 16)

    def test_round_up(self):
        self.assertEqual(round_up(1, 8), 8)
        self.assertEqual(round_up(8, 8), 8)
        self.assertEqual(round_up(9, 8), 16)

    def test_next_power_of_2(self):
        self.assertEqual(next_power_of_2(0), 1)
        self.assertEqual(next_power_of_2(-3), 1)
        self.assertEqual(next_power_of_2(1), 1)
        self.assertEqual(next_power_of_2(5), 8)
        self.assertEqual(next_power_of_2(1024), 1024)
        self.assertEqual(next_power_of_2(1025), 2048)


class TestEnvVarHelpers(unittest.TestCase):
    def setUp(self):
        self.name = "SGLANG_TEST_COMMON_ENV_VAR"
        self.addCleanup(os.environ.pop, self.name, None)

    def test_get_bool_env_var(self):
        for value, expected in [
            ("true", True),
            ("TRUE", True),
            ("1", True),
            ("false", False),
            ("0", False),
            ("garbage", False),
            ("", False),
        ]:
            with self.subTest(value=value):
                os.environ[self.name] = value
                self.assertIs(get_bool_env_var(self.name), expected)

    def test_get_bool_env_var_default(self):
        self.assertIs(get_bool_env_var(self.name), False)
        self.assertIs(get_bool_env_var(self.name, "true"), True)

    def test_get_int_env_var(self):
        os.environ[self.name] = "42"
        self.assertEqual(get_int_env_var(self.name), 42)
        # invalid / blank values fall back to the default
        for value in ["", "  ", "abc", "1.5"]:
            with self.subTest(value=value):
                os.environ[self.name] = value
                self.assertEqual(get_int_env_var(self.name, 7), 7)
        del os.environ[self.name]
        self.assertEqual(get_int_env_var(self.name, 7), 7)

    def test_get_float_env_var(self):
        os.environ[self.name] = "1.5"
        self.assertEqual(get_float_env_var(self.name), 1.5)
        os.environ[self.name] = "abc"
        self.assertEqual(get_float_env_var(self.name, 2.5), 2.5)
        del os.environ[self.name]
        self.assertEqual(get_float_env_var(self.name, 2.5), 2.5)


class TestStringHelpers(unittest.TestCase):
    def test_add_prefix(self):
        self.assertEqual(add_prefix("proj", "layer"), "layer.proj")
        self.assertEqual(add_prefix("proj", ""), "proj")

    def test_nullable_str(self):
        self.assertIsNone(nullable_str(""))
        self.assertIsNone(nullable_str("None"))
        self.assertEqual(nullable_str("value"), "value")

    def test_random_uuid_is_hex_and_unique(self):
        first, second = random_uuid(), random_uuid()
        self.assertNotEqual(first, second)
        self.assertEqual(len(first), 32)
        int(first, 16)  # raises if not hex

    def test_is_remote_url(self):
        self.assertTrue(is_remote_url("s3://bucket/model"))
        self.assertTrue(is_remote_url("http://host:1234/model"))
        self.assertFalse(is_remote_url("/local/path/model"))
        self.assertFalse(is_remote_url(Path("/local/path/model")))

    def test_parse_connector_type(self):
        self.assertEqual(parse_connector_type("s3://bucket/model"), "s3")
        self.assertEqual(parse_connector_type("redis://host:6379/key"), "redis")
        self.assertEqual(parse_connector_type("/local/path"), "")


class TestAddressHelpers(unittest.TestCase):
    def test_is_valid_ipv6_address(self):
        self.assertTrue(is_valid_ipv6_address("::1"))
        self.assertTrue(is_valid_ipv6_address("2001:db8::1"))
        self.assertFalse(is_valid_ipv6_address("127.0.0.1"))
        self.assertFalse(is_valid_ipv6_address("not-an-address"))

    def test_maybe_wrap_ipv6_address(self):
        self.assertEqual(maybe_wrap_ipv6_address("::1"), "[::1]")
        self.assertEqual(maybe_wrap_ipv6_address("127.0.0.1"), "127.0.0.1")
        self.assertEqual(maybe_wrap_ipv6_address("localhost"), "localhost")

    def test_format_tcp_address(self):
        self.assertEqual(
            format_tcp_address("127.0.0.1", 30000), "tcp://127.0.0.1:30000"
        )
        self.assertEqual(format_tcp_address("::1", 30000), "tcp://[::1]:30000")


class TestCollectionHelpers(unittest.TestCase):
    def test_flatten_nested_list(self):
        self.assertEqual(flatten_nested_list([1, [2, [3, 4]], 5]), [1, 2, 3, 4, 5])
        self.assertEqual(flatten_nested_list([]), [])
        self.assertEqual(flatten_nested_list([[], [[]]]), [])
        self.assertEqual(flatten_nested_list(7), [7])

    def test_lru_cache_frozenset_caches_unhashable_args(self):
        calls = []

        @lru_cache_frozenset(maxsize=2)
        def f(config):
            calls.append(config)
            return len(config)

        self.assertEqual(f({"a": 1}), 1)
        self.assertEqual(f({"a": 1}), 1)
        self.assertEqual(len(calls), 1)

        self.assertEqual(f({"a": 1, "b": 2}), 2)
        self.assertEqual(len(calls), 2)

        f.cache_clear()
        self.assertEqual(f({"a": 1}), 1)
        self.assertEqual(len(calls), 3)

    def test_lru_cache_frozenset_evicts_least_recently_used(self):
        calls = []

        @lru_cache_frozenset(maxsize=1)
        def f(values):
            calls.append(values)
            return sum(values)

        self.assertEqual(f([1, 2]), 3)
        self.assertEqual(f([3, 4]), 7)
        # [1, 2] has been evicted, so it is recomputed.
        self.assertEqual(f([1, 2]), 3)
        self.assertEqual(len(calls), 3)

    def test_lru_cache_frozenset_rejects_unconvertible_args(self):
        class Unhashable:
            __hash__ = None

        @lru_cache_frozenset()
        def f(value):
            return value

        with self.assertRaises(TypeError):
            f(Unhashable())


class TestContextManagers(unittest.TestCase):
    def test_empty_context(self):
        with empty_context("ignored", key="ignored") as ctx:
            self.assertIsInstance(ctx, EmptyContextManager)

    def test_temp_attr_context_restores_value(self):
        class Obj:
            attr = "original"

        obj = Obj()
        with temp_attr_context(obj, "attr", "patched"):
            self.assertEqual(obj.attr, "patched")
        self.assertEqual(obj.attr, "original")

    def test_temp_attr_context_restores_on_exception(self):
        class Obj:
            attr = "original"

        obj = Obj()
        with self.assertRaises(RuntimeError):
            with temp_attr_context(obj, "attr", "patched"):
                raise RuntimeError("boom")
        self.assertEqual(obj.attr, "original")

    def test_temp_attr_context_accepts_none_object(self):
        with temp_attr_context(None, "attr", "patched"):
            pass

    def test_withable(self):
        withable = Withable()
        self.assertIsNone(withable.value)
        with withable.with_value("v"):
            self.assertEqual(withable.value, "v")
        self.assertIsNone(withable.value)

    def test_withable_rejects_nested_values(self):
        withable = Withable()
        with withable.with_value("v"):
            with self.assertRaises(AssertionError):
                with withable.with_value("other"):
                    pass

    def test_withable_resets_on_exception(self):
        withable = Withable()
        with self.assertRaises(RuntimeError):
            with withable.with_value("v"):
                raise RuntimeError("boom")
        self.assertIsNone(withable.value)


class TestLazyValue(unittest.TestCase):
    def test_creator_is_called_once_and_lazily(self):
        calls = []

        def creator():
            calls.append(1)
            return "value"

        lazy = LazyValue(creator)
        self.assertEqual(calls, [])
        self.assertEqual(lazy.value, "value")
        self.assertEqual(lazy.value, "value")
        self.assertEqual(len(calls), 1)

    def test_none_result_is_not_recreated(self):
        calls = []

        lazy = LazyValue(lambda: calls.append(1))
        self.assertIsNone(lazy.value)
        self.assertIsNone(lazy.value)
        self.assertEqual(len(calls), 1)


class TestDynamicImport(unittest.TestCase):
    def test_imports_callable(self):
        self.assertIs(dynamic_import("sglang.srt.utils.common.cdiv"), cdiv)

    def test_requires_module_and_name(self):
        with self.assertRaises(ValueError):
            dynamic_import("cdiv")

    def test_missing_attribute(self):
        with self.assertRaises(AttributeError):
            dynamic_import("sglang.srt.utils.common.does_not_exist")


class TestJsonHelpers(unittest.TestCase):
    def test_load_json_config_from_string(self):
        self.assertEqual(load_json_config('{"a": 1}'), {"a": 1})

    def test_load_json_config_from_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "config.json"
            path.write_text('{"b": [1, 2]}')
            self.assertEqual(load_json_config(str(path)), {"b": [1, 2]})

    def test_json_list_type(self):
        self.assertEqual(json_list_type("[1, 2, 3]"), [1, 2, 3])
        with self.assertRaises(argparse.ArgumentTypeError):
            json_list_type("[1, 2,")


class TestRetry(unittest.TestCase):
    def test_returns_first_successful_result(self):
        calls = []

        def fn():
            calls.append(1)
            return "ok"

        self.assertEqual(retry(fn, max_retry=2, initial_delay=0.0), "ok")
        self.assertEqual(len(calls), 1)

    def test_retries_until_success(self):
        calls = []

        def fn():
            calls.append(1)
            if len(calls) < 3:
                raise RuntimeError("transient")
            return "ok"

        self.assertEqual(retry(fn, max_retry=5, initial_delay=0.0, max_delay=0.0), "ok")
        self.assertEqual(len(calls), 3)

    def test_raises_after_max_retry(self):
        calls = []

        def fn():
            calls.append(1)
            raise RuntimeError("always fails")

        with self.assertRaises(Exception) as ctx:
            retry(fn, max_retry=2, initial_delay=0.0, max_delay=0.0)
        self.assertIn("exceed maximum number of retries", str(ctx.exception))
        self.assertEqual(len(calls), 3)

    def test_stops_when_should_retry_is_false(self):
        calls = []

        def fn():
            calls.append(1)
            raise ValueError("fatal")

        with self.assertRaises(Exception) as ctx:
            retry(
                fn,
                max_retry=5,
                initial_delay=0.0,
                should_retry=lambda e: not isinstance(e, ValueError),
            )
        self.assertIn("should not be retried", str(ctx.exception))
        self.assertEqual(len(calls), 1)

    def test_does_not_retry_skipped_tests(self):
        calls = []

        def fn():
            calls.append(1)
            raise unittest.SkipTest("skip")

        with self.assertRaises(unittest.SkipTest):
            retry(fn, max_retry=5, initial_delay=0.0)
        self.assertEqual(len(calls), 1)


class TestPackageVersionCheck(unittest.TestCase):
    def test_installed_package(self):
        self.assertTrue(check_pkg_version_at_least("torch", "0.0.1"))
        self.assertFalse(check_pkg_version_at_least("torch", "999.0.0"))

    def test_missing_package(self):
        self.assertFalse(
            check_pkg_version_at_least("sglang_definitely_not_installed", "0.0.1")
        )


class TestMultiprocessingSerializer(unittest.TestCase):
    def test_round_trip_bytes(self):
        obj = {"a": [1, 2, 3], "b": "text"}
        data = MultiprocessingSerializer.serialize(obj)
        self.assertIsInstance(data, bytes)
        self.assertEqual(MultiprocessingSerializer.deserialize(data), obj)

    def test_round_trip_base64_string(self):
        obj = ("tuple", 1)
        data = MultiprocessingSerializer.serialize(obj, output_str=True)
        self.assertIsInstance(data, str)
        self.assertEqual(MultiprocessingSerializer.deserialize(data), obj)

    def test_round_trip_tensor(self):
        tensor = torch.arange(4, dtype=torch.int32)
        restored = MultiprocessingSerializer.deserialize(
            MultiprocessingSerializer.serialize(tensor)
        )
        self.assertTrue(torch.equal(tensor, restored))

    def test_disallowed_module_is_blocked(self):
        buf = io.BytesIO()
        # `pathlib.Path` is not in the allowlist of safe modules.
        pickle.Pickler(buf).dump(Path("/tmp"))
        with self.assertRaises(RuntimeError) as ctx:
            MultiprocessingSerializer.deserialize(buf.getvalue())
        self.assertIn("Blocked unsafe class loading", str(ctx.exception))

    def test_denied_class_is_blocked(self):
        class EvalPayload:
            def __reduce__(self):
                return eval, ("1 + 1",)

        data = pickle.dumps(EvalPayload())
        with self.assertRaises(RuntimeError) as ctx:
            MultiprocessingSerializer.deserialize(data)
        self.assertIn("Blocked unsafe class loading", str(ctx.exception))


class TestPagingHelpers(unittest.TestCase):
    def test_get_extend_input_len_swa_limit(self):
        self.assertEqual(
            get_extend_input_len_swa_limit(
                sliding_window_size=1024, chunked_prefill_size=512, page_size=1
            ),
            1 + 2 * 1024,
        )
        # chunked prefill larger than the sliding window dominates
        self.assertEqual(
            get_extend_input_len_swa_limit(
                sliding_window_size=128, chunked_prefill_size=2048, page_size=16
            ),
            16 + 2 * 2048,
        )

    def test_get_num_new_pages_extend(self):
        seq_lens = torch.tensor([10, 20], dtype=torch.int32)
        prefix_lens = torch.tensor([0, 8], dtype=torch.int32)
        # ceil(10/4) - ceil(0/4) = 3, ceil(20/4) - ceil(8/4) = 3
        self.assertEqual(
            get_num_new_pages(seq_lens=seq_lens, page_size=4, prefix_lens=prefix_lens),
            6,
        )

    def test_get_num_new_pages_extend_no_new_page(self):
        seq_lens = torch.tensor([4], dtype=torch.int32)
        prefix_lens = torch.tensor([4], dtype=torch.int32)
        self.assertEqual(
            get_num_new_pages(seq_lens=seq_lens, page_size=4, prefix_lens=prefix_lens),
            0,
        )

    def test_get_num_new_pages_decode(self):
        # A new page starts exactly when seq_len % page_size == 1.
        seq_lens = torch.tensor([4, 5, 9, 10], dtype=torch.int32)
        self.assertEqual(
            get_num_new_pages(seq_lens=seq_lens, page_size=4, decode=True), 2
        )

    def test_get_num_new_pages_requires_cpu_tensor_and_decode_flag(self):
        seq_lens = torch.tensor([4], dtype=torch.int32)
        with self.assertRaises(AssertionError):
            get_num_new_pages(seq_lens=seq_lens, page_size=4)


class TestCalcDiff(unittest.TestCase):
    def test_identical_tensors(self):
        x = torch.tensor([1.0, 2.0, 3.0])
        self.assertAlmostEqual(calc_diff(x, x.clone()), 0.0, places=6)

    def test_opposite_tensors(self):
        x = torch.tensor([1.0, 2.0, 3.0])
        self.assertAlmostEqual(calc_diff(x, -x), 2.0, places=6)


class TestConcurrentCounter(unittest.IsolatedAsyncioTestCase):
    async def test_increment_and_decrement(self):
        counter = ConcurrentCounter(initial=2)
        self.assertEqual(counter.value(), 2)
        await counter.increment(3)
        self.assertEqual(counter.value(), 5)
        await counter.decrement()
        self.assertEqual(counter.value(), 4)

    def test_repr(self):
        self.assertEqual(repr(ConcurrentCounter(3)), "<ConcurrentCounter value=3>")

    async def test_wait_for_zero(self):
        counter = ConcurrentCounter(initial=2)
        waiter = asyncio.create_task(counter.wait_for_zero())

        await counter.decrement()
        await asyncio.sleep(0)
        self.assertFalse(waiter.done())

        await counter.decrement()
        await asyncio.wait_for(waiter, timeout=1.0)
        self.assertEqual(counter.value(), 0)

    async def test_wait_for_custom_condition(self):
        counter = ConcurrentCounter()
        waiter = asyncio.create_task(counter.wait_for(lambda count: count >= 3))

        await counter.increment(1)
        await asyncio.sleep(0)
        self.assertFalse(waiter.done())

        await counter.increment(2)
        await asyncio.wait_for(waiter, timeout=1.0)

    async def test_no_notify_does_not_wake_waiters(self):
        counter = ConcurrentCounter(initial=1)
        waiter = asyncio.create_task(counter.wait_for_zero())
        await asyncio.sleep(0)

        await counter.decrement(notify_all=False)
        await asyncio.sleep(0.05)
        self.assertFalse(waiter.done())

        # A later notifying update wakes the waiter up.
        await counter.increment(0)
        await asyncio.wait_for(waiter, timeout=1.0)


if __name__ == "__main__":
    unittest.main()
