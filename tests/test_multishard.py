"""Pruebas offline para streaming multi-shard uint16."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from millm_studio.data_pipeline import write_shards_from_bin
from millm_studio.train_pretrain import MultiShardTokenReader


class MultiShardTests(unittest.TestCase):
    def test_shards_manifest_and_block_read_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            bin_p = tpath / "pretrain_tokens.bin"
            data = np.arange(0, 6000, dtype=np.uint16)
            data.tofile(bin_p)

            shards_dir = tpath / "shards"
            # 3 shards de 2048 tokens -> permite verificar cruces de frontera entre shards
            manifest = write_shards_from_bin(str(bin_p), str(shards_dir), tokens_per_shard=2048)
            self.assertTrue((shards_dir / "shards_manifest.json").is_file())
            loaded = json.loads((shards_dir / "shards_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["total_tokens"], 6000)
            self.assertEqual(manifest["num_shards"], 3)

            reader = MultiShardTokenReader(str(shards_dir))
            self.assertEqual(len(reader), 6000)
            # Bloque 15 con seq_len=128 empieza en 1920 y cruza la frontera del shard 0 (2048) hacia el shard 1
            seq = reader.read_block(15, 128)
            np.testing.assert_array_equal(seq, data[15 * 128 : 16 * 128])
            # Último shard
            seq_last = reader.read_block(40, 128)
            np.testing.assert_array_equal(seq_last, data[40 * 128 : 41 * 128])
            reader.close()


if __name__ == "__main__":
    unittest.main()
