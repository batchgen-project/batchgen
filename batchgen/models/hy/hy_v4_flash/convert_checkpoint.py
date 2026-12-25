"""Convert an indexed Flash release to the single-node native weight format."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from batchgen.ckpt_converter.ckpt_converter import LogicalRecord, ckpt_converter
from .config import load_serving_config
from .hy_v4_flash_publication import build_publication_manifest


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


def convert_checkpoint(checkpoint_dir, output_dir, *, workers=1, load_dfly=False):
    source, dest = Path(checkpoint_dir), Path(output_dir)
    config = load_serving_config(source)
    manifest = build_publication_manifest(source, config, load_dfly=load_dfly)
    if dest.exists():
        raise FileExistsError(f"Conversion destination already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp) / "converted"
        staging.mkdir()

        def convert(shard):
            served, records = _shard_arguments(shard)
            ckpt_converter().convert(str(shard.source_path), str(staging),
                                     served_tensor_names=served, logical_records=records)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(convert, manifest.shards))
        manifest.validate_converted(staging)
        if load_dfly:
            (staging / "dfly.enabled").touch()
        staging.rename(dest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--load-dfly", action="store_true")
    convert_checkpoint(**vars(parser.parse_args()))
