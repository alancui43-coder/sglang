import os
import unittest
import warnings
from contextlib import ExitStack

from sglang.srt.environ import (
    EnvBool,
    EnvField,
    EnvFloat,
    EnvInt,
    EnvStr,
    EnvTuple,
    envs,
    temp_set_env,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="default")


def _make_field(field_cls, default, name="SGLANG_TEST_ENVIRON_FIELD"):
    """Build a standalone field, bypassing the `Envs` descriptor machinery."""
    field = field_cls(default)
    field.name = name
    return field


class TestEnvFieldParsing(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.environ.pop, "SGLANG_TEST_ENVIRON_FIELD", None)

    def test_bool_truthy_and_falsy_values(self):
        field = _make_field(EnvBool, False)
        for value in ["true", "TRUE", "1", "yes", "Y"]:
            field.set(value)
            self.assertIs(field.get(), True, value)
        for value in ["false", "False", "0", "no", "N"]:
            field.set(value)
            self.assertIs(field.get(), False, value)

    def test_invalid_value_warns_and_falls_back_to_default(self):
        for field, bad_value in [
            (_make_field(EnvBool, True), "maybe"),
            (_make_field(EnvInt, 7), "3.5"),
            (_make_field(EnvFloat, 1.5), "abc"),
        ]:
            with self.subTest(field=type(field).__name__):
                field.set(bad_value)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    self.assertEqual(field.get(), field.default)
                self.assertEqual(len(caught), 1)
                self.assertIn(field.name, str(caught[0].message))

    def test_int_and_float_parsing(self):
        int_field = _make_field(EnvInt, 0)
        int_field.set("-12")
        self.assertEqual(int_field.get(), -12)

        float_field = _make_field(EnvFloat, 0.0)
        float_field.set("1.25")
        self.assertEqual(float_field.get(), 1.25)
        # ints are valid floats
        float_field.set("3")
        self.assertEqual(float_field.get(), 3.0)

    def test_str_parsing_keeps_raw_value(self):
        field = _make_field(EnvStr, "")
        field.set("  spaced value ")
        self.assertEqual(field.get(), "  spaced value ")

    def test_tuple_parsing_strips_and_drops_empty_entries(self):
        field = _make_field(EnvTuple, tuple())
        field.set("a, b ,,c,")
        self.assertEqual(field.get(), ("a", "b", "c"))
        field.set("")
        self.assertEqual(field.get(), tuple())

    def test_base_field_parse_is_abstract(self):
        field = _make_field(EnvField, None)
        field.set("x")
        with self.assertRaises(NotImplementedError):
            field.get()


class TestEnvFieldLifecycle(unittest.TestCase):
    def setUp(self):
        self.field = _make_field(EnvBool, False)
        self.addCleanup(self.field.clear)

    def test_default_when_unset(self):
        self.assertFalse(self.field.is_set())
        self.assertIs(self.field.get(), False)

    def test_set_and_clear(self):
        self.field.set(True)
        self.assertTrue(self.field.is_set())
        self.assertIs(self.field.get(), True)
        self.field.clear()
        self.assertFalse(self.field.is_set())
        self.assertIs(self.field.get(), False)

    def test_explicit_none_is_distinct_from_unset(self):
        self.field.set(None)
        self.assertTrue(self.field.is_set())
        self.assertIsNone(self.field.get())
        self.assertEqual(os.environ[self.field.name], "None")

        self.field.clear()
        self.assertIs(self.field.get(), False)

    def test_override_restores_previous_value(self):
        self.field.set(True)
        with self.field.override(False):
            self.assertIs(self.field.get(), False)
        self.assertIs(self.field.get(), True)

    def test_override_restores_unset_state(self):
        with self.field.override(True):
            self.assertTrue(self.field.is_set())
        self.assertFalse(self.field.is_set())
        self.assertIs(self.field.get(), False)

    def test_override_restores_explicit_none(self):
        self.field.set(None)
        with self.field.override(True):
            self.assertIs(self.field.get(), True)
        self.assertTrue(self.field.is_set())
        self.assertIsNone(self.field.get())

    def test_override_none_over_value(self):
        self.field.set(True)
        with self.field.override(None):
            self.assertIsNone(self.field.get())
        self.assertIs(self.field.get(), True)

    def test_override_with_exit_stack(self):
        self.field.set(True)
        exit_stack = ExitStack()
        exit_stack.enter_context(self.field.override(False))
        self.assertIs(self.field.get(), False)
        exit_stack.close()
        self.assertIs(self.field.get(), True)

    def test_implicit_bool_and_len_are_rejected(self):
        message = "Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"
        with self.assertRaises(RuntimeError) as ctx:
            bool(self.field)
        self.assertIn(message, str(ctx.exception))

        with self.assertRaises(RuntimeError) as ctx:
            len(self.field)
        self.assertIn(message, str(ctx.exception))


class TestEnvsRegistry(unittest.TestCase):
    def test_fields_know_their_own_name(self):
        self.assertEqual(envs.SGLANG_IS_IN_CI.name, "SGLANG_IS_IN_CI")

    def test_set_name_is_disallowed_after_initialization(self):
        # Python wraps a failing `__set_name__` in a RuntimeError.
        with self.assertRaises(RuntimeError) as ctx:

            class Alias:
                A = envs.SGLANG_IS_IN_CI

        self.assertIsInstance(ctx.exception.__cause__, AssertionError)
        self.assertIn("is not allowed", str(ctx.exception.__cause__))

    def test_override_on_real_env_var(self):
        with envs.SGLANG_IS_IN_CI.override(True):
            self.assertIs(envs.SGLANG_IS_IN_CI.get(), True)
            self.assertEqual(os.environ["SGLANG_IS_IN_CI"], "True")


class TestTempSetEnv(unittest.TestCase):
    def test_sets_and_restores_values(self):
        os.environ["TEST_TEMP_SET_ENV_EXISTING"] = "original"
        self.addCleanup(os.environ.pop, "TEST_TEMP_SET_ENV_EXISTING", None)
        self.addCleanup(os.environ.pop, "TEST_TEMP_SET_ENV_NEW", None)

        with temp_set_env(
            TEST_TEMP_SET_ENV_EXISTING="patched", TEST_TEMP_SET_ENV_NEW="added"
        ):
            self.assertEqual(os.environ["TEST_TEMP_SET_ENV_EXISTING"], "patched")
            self.assertEqual(os.environ["TEST_TEMP_SET_ENV_NEW"], "added")

        self.assertEqual(os.environ["TEST_TEMP_SET_ENV_EXISTING"], "original")
        self.assertNotIn("TEST_TEMP_SET_ENV_NEW", os.environ)

    def test_none_removes_variable_within_context(self):
        os.environ["TEST_TEMP_SET_ENV_KEY"] = "original"
        self.addCleanup(os.environ.pop, "TEST_TEMP_SET_ENV_KEY", None)

        with temp_set_env(TEST_TEMP_SET_ENV_KEY=None):
            self.assertNotIn("TEST_TEMP_SET_ENV_KEY", os.environ)

        self.assertEqual(os.environ["TEST_TEMP_SET_ENV_KEY"], "original")

    def test_non_str_values_are_stringified(self):
        self.addCleanup(os.environ.pop, "TEST_TEMP_SET_ENV_INT", None)
        with temp_set_env(TEST_TEMP_SET_ENV_INT=5):
            self.assertEqual(os.environ["TEST_TEMP_SET_ENV_INT"], "5")

    def test_restores_on_exception(self):
        self.addCleanup(os.environ.pop, "TEST_TEMP_SET_ENV_RAISES", None)
        with self.assertRaises(RuntimeError):
            with temp_set_env(TEST_TEMP_SET_ENV_RAISES="value"):
                raise RuntimeError("boom")
        self.assertNotIn("TEST_TEMP_SET_ENV_RAISES", os.environ)

    def test_rejects_sglang_env_vars(self):
        for key in ["SGLANG_FOO", "SGL_FOO"]:
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    with temp_set_env(**{key: "1"}):
                        pass
                self.assertNotIn(key, os.environ)


if __name__ == "__main__":
    unittest.main()
