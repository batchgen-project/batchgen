"""Convert the public HY4 checkpoint into the served-only native layout.

The publication manifest (``build_publication_manifest``) is the single source
of truth: each HF shard becomes one flat ``.bin``/``.json`` pair whose physical
extents and logical records must match the manifest byte-for-byte, because
``HyV4NativeParameterServer.Init`` re-derives the same manifest and refuses a
converted directory that deviates (``manifest.validate_converted``).

The converter writes each physical source once, ordered by descending element
size and then by name — the same ordering the manifest uses — so the derived
offsets agree without any coordination beyond the record table itself.

Usage:
    python -m batchgen.models.hy.hy_v4.convert_checkpoint \
        --checkpoint-dir <hf checkpoint dir> \
        --output-dir <converted dir> \
        [--workers 8]
"""

import argparse
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from batchgen.ckpt_converter.ckpt_converter import LogicalRecord, ckpt_converter

from .config import load_checkpoint_config
from .hy_v4_publication import build_publication_manifest

logger = logging.getLogger(__name__)


def _shard_arguments(shard):
    """The converter inputs for one manifest shard (served names + records)."""
    served = [extent.source_name for extent in shard.extents]
    records = [
        LogicalRecord(
            name,
            record.extent.source_name,
            record.tensor.offset - record.extent.tensor.offset,
            tuple(record.tensor.shape),
        )
        for name, record in shard.records.items()
    ]
    return served, records


def convert_checkpoint(checkpoint_dir, output_dir, *, workers=8, load_dfly: bool = False):
    """Convert every served shard and validate the result against the manifest."""
    checkpoint_dir = Path(checkpoint_dir)
    output_dir = Path(output_dir)
    config = load_checkpoint_config(checkpoint_dir, publication=True, load_dfly=load_dfly)
    manifest = build_publication_manifest(checkpoint_dir, config, load_dfly=load_dfly)
    output_dir.mkdir(parents=True, exist_ok=True)
    converter = ckpt_converter()

    def _convert(shard):
        served, records = _shard_arguments(shard)
        start = time.monotonic()
        converter.convert(
            str(shard.source_path),
            str(output_dir),
            served_tensor_names=served,
            logical_records=records,
        )
        logger.info(
            "converted %s: %d records, %d bytes, %.1fs",
            shard.bin_name, len(shard.records), shard.byte_size,
            time.monotonic() - start,
        )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        # list() propagates the first worker exception instead of dropping it.
        list(pool.map(_convert, manifest.shards))

    manifest.validate_converted(output_dir)
    logger.info(
        "validated %d shards, %d logical records, payload %d bytes, "
        "reservation %d bytes",
        len(manifest.shards), manifest.logical_record_count,
        manifest.payload_bytes, manifest.reservation_bytes,
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--load-dfly", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    convert_checkpoint(args.checkpoint_dir, args.output_dir, workers=args.workers,
                       load_dfly=args.load_dfly)


if __name__ == "__main__":
    main()
