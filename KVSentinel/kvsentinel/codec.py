"""Independent scalar reference for the KVSentinel v1 block format."""

from dataclasses import dataclass
import math
import struct
import zlib

TOKENS = 16
HEAD_DIM = 64
VALUES = TOKENS * HEAD_DIM
MIN_EXPONENT = -30
MAX_EXPONENT = 10
FP16_MAX = 65504.0

FP16 = struct.Struct(f"<{VALUES}e")
HEADER = struct.Struct("<bBH")
PAYLOAD = struct.Struct(f"<{VALUES}b")
CHECKSUM = struct.Struct("<I")
BODY_BYTES = HEADER.size + PAYLOAD.size
BLOCK_BYTES = BODY_BYTES + CHECKSUM.size


class BlockError(ValueError):
    """An encoded block failed integrity or format validation."""


@dataclass(frozen=True)
class DecodedBlock:
    block_id: int
    exponent: int
    fp16: bytes


def pack_block(fp16: bytes, block_id: int) -> bytes:
    """Encode one finite, little-endian FP16 block, in token-major order."""
    if len(fp16) != FP16.size:
        raise ValueError(f"expected {FP16.size} input bytes")
    if not 0 <= block_id <= 0xFFFF:
        raise ValueError("block_id must fit in uint16")

    values = FP16.unpack(fp16)
    if any(not math.isfinite(value) for value in values):
        raise ValueError("FP16 values must be finite")

    magnitude = max(map(abs, values))
    exponent = MIN_EXPONENT
    while magnitude > math.ldexp(127.0, exponent):
        exponent += 1
    quantized = [round(math.ldexp(value, -exponent)) for value in values]
    body = HEADER.pack(exponent, 0, block_id) + PAYLOAD.pack(*quantized)
    return body + CHECKSUM.pack(zlib.crc32(body))


def unpack_block(encoded: bytes, *, expected_id: int | None = None) -> DecodedBlock:
    """Verify the checksum before decoding. Return canonical little-endian FP16."""
    if len(encoded) != BLOCK_BYTES:
        raise BlockError(f"expected {BLOCK_BYTES} encoded bytes")
    stored_crc, = CHECKSUM.unpack_from(encoded, BODY_BYTES)
    if zlib.crc32(encoded[:BODY_BYTES]) != stored_crc:
        raise BlockError("CRC mismatch")

    exponent, flags, block_id = HEADER.unpack_from(encoded)
    if flags != 0 or not MIN_EXPONENT <= exponent <= MAX_EXPONENT:
        raise BlockError("invalid header")
    if expected_id is not None and expected_id != block_id:
        raise BlockError("unexpected block ID")

    quantized = PAYLOAD.unpack_from(encoded, HEADER.size)
    if -128 in quantized:
        raise BlockError("invalid INT8 value")
    restored = []
    for value in quantized:
        scaled = math.ldexp(value, exponent)
        restored.append(max(-FP16_MAX, min(FP16_MAX, scaled)))
    return DecodedBlock(block_id, exponent, FP16.pack(*restored))
