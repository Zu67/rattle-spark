import tempfile
import unittest
from pathlib import Path

from rattle_spark.codec import decode_input, encode_input
from rattle_spark.fixtures import FixtureCache, case_int32_columns, case_int32_fields, rsk1_header
from rattle_spark.types import DataType, Field


class FixtureCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cache = FixtureCache(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def test_builds_once_then_reuses_rsk1_bytes(self):
        fields = case_int32_fields()
        columns = case_int32_columns(64)
        first = self.cache.get_or_build("case-int32-mod", fields, columns=columns)
        self.assertFalse(first.cache_hit)
        self.assertGreater(first.encode_seconds, 0.0)
        self.assertEqual(first.payload[:4], b"RSK1")
        nrows, ncols = rsk1_header(first.payload)
        self.assertEqual((nrows, ncols), (64, 2))
        decoded_rows, decoded = decode_input(first.payload)
        self.assertEqual(decoded_rows, 64)
        self.assertEqual(decoded[0][1], columns[0])
        self.assertEqual(decoded[1][1], columns[1])

        second = self.cache.get_or_build("case-int32-mod", fields, columns=columns)
        self.assertTrue(second.cache_hit)
        self.assertEqual(second.encode_seconds, 0.0)
        self.assertEqual(second.key, first.key)
        self.assertEqual(second.payload, first.payload)

    def test_different_row_counts_do_not_collide(self):
        fields = case_int32_fields()
        small = self.cache.get_or_build("case-int32-mod", fields, columns=case_int32_columns(8))
        large = self.cache.get_or_build("case-int32-mod", fields, columns=case_int32_columns(16))
        self.assertNotEqual(small.key, large.key)
        self.assertEqual(rsk1_header(small.payload)[0], 8)
        self.assertEqual(rsk1_header(large.payload)[0], 16)

    def test_null_validity_bits_are_lsb_first(self):
        fields = (Field("a", DataType.INT32, True),)
        column = [None, 1, None, 3, 4, 5, 6, 7, None]
        fixture = self.cache.get_or_build("null-bits", fields, columns=[column])
        # Row 0 is the LSB of byte 0, row 8 is the LSB of byte 1.
        header = 12 + 1  # RSK1 + nrows/ncols + type code
        vlen = (len(column) + 7) // 8
        validity = fixture.payload[header : header + vlen]
        self.assertEqual(validity[0] & 1, 0)
        self.assertEqual((validity[0] >> 1) & 1, 1)
        self.assertEqual((validity[0] >> 2) & 1, 0)
        self.assertEqual(validity[1] & 1, 0)

    def test_identical_schema_different_content_does_not_collide(self):
        fields = case_int32_fields()
        first = self.cache.get_or_build("same-schema", fields, columns=[[1, 2], [3, 4]])
        second = self.cache.get_or_build("same-schema", fields, columns=[[5, 6], [7, 8]])
        self.assertNotEqual(first.key, second.key)
        self.assertNotEqual(first.payload, second.payload)
        _, decoded_first = decode_input(first.payload)
        _, decoded_second = decode_input(second.payload)
        self.assertEqual(decoded_first[0][1], [1, 2])
        self.assertEqual(decoded_second[0][1], [5, 6])
        again = self.cache.get_or_build("same-schema", fields, columns=[[1, 2], [3, 4]])
        self.assertTrue(again.cache_hit)
        self.assertEqual(again.key, first.key)

    def test_builder_only_different_content_does_not_collide(self):
        fields = case_int32_fields()

        def build(columns):
            return self.cache.get_or_build(
                "builder-only",
                fields,
                extra={"nrows": 2},
                builder=lambda: encode_input(fields, columns),
            )

        first = build([[1, 2], [3, 4]])
        second = build([[5, 6], [7, 8]])
        self.assertNotEqual(first.key, second.key)
        self.assertNotEqual(first.payload, second.payload)
        _, decoded_first = decode_input(first.payload)
        _, decoded_second = decode_input(second.payload)
        self.assertEqual(decoded_first[0][1], [1, 2])
        self.assertEqual(decoded_second[0][1], [5, 6])
        again = build([[1, 2], [3, 4]])
        self.assertTrue(again.cache_hit)
        self.assertEqual(again.key, first.key)

    def test_encode_roundtrip_negatives_and_bounds(self):
        fields = (Field("a", DataType.INT64, True),)
        column = [None, -1, 0, 1, -(2**63), 2**63 - 1]
        payload = encode_input(fields, [column])
        _, decoded = decode_input(payload)
        self.assertEqual(decoded[0][1], column)


if __name__ == "__main__":
    unittest.main()
