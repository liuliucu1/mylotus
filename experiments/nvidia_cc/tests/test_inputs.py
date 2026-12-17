import json
import tempfile
import unittest
from pathlib import Path

from experiments.nvidia_cc.inputs import (
    TokenFixture,
    fixture_sha256,
    load_fixture,
    make_context_fixtures,
    write_fixture,
)


class TokenFixtureTest(unittest.TestCase):
    def test_contexts_are_prefixes_of_one_canonical_stream(self):
        fixtures = make_context_fixtures(
            model="Qwen3-test",
            tokenizer_revision="rev-a",
            vocab_size=128,
            context_lengths=[16, 4, 8, 4],
            seed=7,
            minimum_token_id=3,
        )
        self.assertEqual([fixture.context_length for fixture in fixtures], [4, 8, 16])
        self.assertEqual(fixtures[0].token_ids, fixtures[-1].token_ids[:4])
        self.assertTrue(all(3 <= token < 128 for token in fixtures[-1].token_ids))

    def test_fixture_hash_is_canonical_and_round_trips(self):
        fixture = make_context_fixtures(
            "Qwen3-test", "token-rev", 64, [8], seed=11
        )[0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokens.json"
            written_hash = write_fixture(str(path), fixture)
            restored, loaded_hash = load_fixture(str(path))
        self.assertEqual(restored, fixture)
        self.assertEqual(written_hash, fixture_sha256(fixture))
        self.assertEqual(loaded_hash, written_hash)

    def test_tampered_length_is_rejected(self):
        fixture = TokenFixture(
            model="m", tokenizer_revision="r", vocab_size=8,
            context_length=2, seed=1, token_ids=[1],
        )
        with self.assertRaisesRegex(ValueError, "token count"):
            fixture.validate()


if __name__ == "__main__":
    unittest.main()
