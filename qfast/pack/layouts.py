from __future__ import annotations


TILE8X64_BYTES = 272
QKV_Z_INTERLEAVED_SLOT_BYTES = TILE8X64_BYTES * 2
QKV_Z_INTERLEAVED_LAYOUT = "INT4_TILE8X64_QKV_Z_INTERLEAVED_V2"


def interleave_qkv_z_tile8x64(
    qkv_payload: bytes | bytearray,
    z_payload: bytes | bytearray,
    *,
    qkv_rows: int,
    z_rows: int,
    cols: int,
) -> bytes:
    col_groups = (cols + 63) // 64
    qkv_tiles = (qkv_rows + 7) // 8
    z_tiles = (z_rows + 7) // 8
    grouped_tiles = max(qkv_tiles, z_tiles)
    expected_qkv = col_groups * qkv_tiles * TILE8X64_BYTES
    expected_z = col_groups * z_tiles * TILE8X64_BYTES
    if len(qkv_payload) < expected_qkv or len(z_payload) < expected_z:
        raise ValueError(
            "packed payload too small: "
            f"qkv {len(qkv_payload)}/{expected_qkv}, z {len(z_payload)}/{expected_z}"
        )

    out = bytearray(col_groups * grouped_tiles * QKV_Z_INTERLEAVED_SLOT_BYTES)
    for group in range(col_groups):
        for tile in range(grouped_tiles):
            dst = (group * grouped_tiles + tile) * QKV_Z_INTERLEAVED_SLOT_BYTES
            if tile < qkv_tiles:
                src = (group * qkv_tiles + tile) * TILE8X64_BYTES
                out[dst : dst + TILE8X64_BYTES] = qkv_payload[src : src + TILE8X64_BYTES]
            if tile < z_tiles:
                src = (group * z_tiles + tile) * TILE8X64_BYTES
                z_dst = dst + TILE8X64_BYTES
                out[z_dst : z_dst + TILE8X64_BYTES] = z_payload[src : src + TILE8X64_BYTES]
    return bytes(out)
