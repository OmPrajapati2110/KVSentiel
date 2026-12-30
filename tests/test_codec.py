import math
import random
import struct
import unittest
import zlib

from kvsentinel import codec as c


class CodecTest(unittest.TestCase):
    def test_zero_block_has_stable_wire_format(self):
        packed = c.pack_block(bytes(c.FP16.size), 0x1234)
        self.assertEqual(len(packed), 1032)
        self.assertEqual(packed[:4], bytes.fromhex("e2003412"))
        self.assertEqual(packed[4:c.BODY_BYTES], bytes(1024))
        self.assertEqual(c.unpack_block(packed, expected_id=0x1234).fp16, bytes(2048))

    def test_ties_to_even_subnormal_and_fp16_limit(self):
        values = [127, 0.5, 1.5, 2.5, -1.5, -2.5] + [0] * (c.VALUES - 6)
        encoded = c.pack_block(c.FP16.pack(*values), 1)
        self.assertEqual(c.PAYLOAD.unpack_from(encoded, 4)[:6], (127, 0, 2, 2, -2, -2))
        for value in (math.ldexp(1, -24), -65504.0, 65504.0):
            packed = c.pack_block(c.FP16.pack(*([value] * c.VALUES)), 0)
            self.assertEqual(c.FP16.unpack(c.unpack_block(packed).fp16)[0], value)

    def test_header_payload_and_checksum_corruption(self):
        encoded = c.pack_block(bytes(c.FP16.size), 0)
        for offset in (0, 1, 2, 3, 4, c.BODY_BYTES - 1, c.BODY_BYTES, c.BLOCK_BYTES - 1):
            with self.subTest(offset=offset):
                damaged = bytearray(encoded)
                damaged[offset] ^= 1
                with self.assertRaisesRegex(c.BlockError, "CRC mismatch"):
                    c.unpack_block(damaged)

    def test_valid_checksum_does_not_override_format_checks(self):
        encoded = c.pack_block(bytes(c.FP16.size), 2)
        for offset, value in ((0, 11), (1, 1), (4, 0x80)):
            body = bytearray(encoded[:c.BODY_BYTES])
            body[offset] = value
            with self.assertRaises(c.BlockError):
                c.unpack_block(bytes(body) + c.CHECKSUM.pack(zlib.crc32(body)))
        with self.assertRaisesRegex(c.BlockError, "unexpected block ID"):
            c.unpack_block(encoded, expected_id=3)
        with self.assertRaises(c.BlockError):
            c.unpack_block(encoded[:-1])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            c.pack_block(b"", 0)
        with self.assertRaises(ValueError):
            c.pack_block(bytes(c.FP16.size), 65536)
        for bits in (0x7C00, 0xFC00, 0x7E00):
            value = struct.pack("<H", bits) + bytes(c.FP16.size - 2)
            with self.assertRaisesRegex(ValueError, "finite"):
                c.pack_block(value, 0)

    def test_random_blocks_have_bounded_error_and_minimal_scale(self):
        randomizer = random.Random(2110)
        for block_id in range(64):
            scale = math.ldexp(1, randomizer.randint(-20, 15))
            values = [randomizer.uniform(-1, 1) * scale for _ in range(c.VALUES)]
            raw = c.FP16.pack(*values)
            packed = c.pack_block(raw, block_id)
            decoded = c.unpack_block(packed, expected_id=block_id)
            source = c.FP16.unpack(raw)
            magnitude = max(map(abs, source))
            if decoded.exponent > c.MIN_EXPONENT:
                self.assertGreater(magnitude, math.ldexp(127, decoded.exponent - 1))
            self.assertLessEqual(magnitude, math.ldexp(127, decoded.exponent))
            self.assertLessEqual(
                max(abs(a - b) for a, b in zip(source, c.FP16.unpack(decoded.fp16))),
                math.ldexp(1, decoded.exponent - 1),
            )
