"""Decode the SLPZ storage format before handing Slippi bytes to Peppi."""


def decompress_slpz_bytes(data: bytes) -> bytes:
  from slippi_slpz_native import decode
  return decode(data)
