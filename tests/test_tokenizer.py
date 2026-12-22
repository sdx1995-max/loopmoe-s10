import json

import pytest

from loopmoe.tokenizer import BPETokenizer, DEFAULT_SPECIAL_TOKENS


SAMPLE_TEXTS = [
    "Once upon a time there was a little cat. The cat sat on the mat and looked at the moon.\n",
    "Lily and Tom went to the park. They played with a red ball and laughed together.\n",
    "int main() { printf(\"Hello, world!\\n\"); return 0; }\n",
    "int add(int a, int b) { return a + b; }\n",
    "for (int i = 0; i < 10; i++) { sum += arr[i]; }\n",
    "#include <stdio.h>\n#include <stdlib.h>\n",
    "Compute 47 + 38.\nStep 1: ones 7 + 8 = 15, write 5 carry 1.\nStep 2: tens 4 + 3 + 1 = 8.\nAnswer: #### 85\n",
    "All cats are animals. Some animals are furry. Therefore, some cats may be furry.\n",
    "If A > B and B > C then A > C. Truth table: 1 AND 0 = 0; 1 OR 0 = 1; NOT 0 = 1.\n",
    "The quick brown fox jumps over the lazy dog. Don't forget it's a test.\n",
]

CODE_TEXT = """#include <iostream>
struct Node { int value; Node* next; };
int sum(int* arr, int n) {
    int total = 0;
    for (int i = 0; i < n; ++i) { total += arr[i]; }
    return total;
}
int main() {
    int a[4] = {1, 2, 3, 4};
    std::cout << sum(a, 4) << std::endl;
    return 0;
}
"""


@pytest.fixture(scope="module")
def tokenizer():
    torch = pytest.importorskip  # noqa: F841  (no torch needed)
    repeat_count = 40
    repeats = SAMPLE_TEXTS * repeat_count
    return BPETokenizer.train(iter(repeats), vocab_size=360, max_chars=2_000_000, verbose=False)


def test_vocab_and_specials(tokenizer):
    assert tokenizer.vocab_size == 360
    assert len(tokenizer.merges) == 360 - 256
    assert tokenizer.total_vocab_size == 360 + len(DEFAULT_SPECIAL_TOKENS)
    assert tokenizer.pad_id == 360
    assert tokenizer.bos_id == 361
    assert tokenizer.eos_id == 362


def test_roundtrip_ascii_and_unicode(tokenizer):
    for text in SAMPLE_TEXTS + [CODE_TEXT]:
        ids = tokenizer.encode(text)
        assert all(0 <= i < tokenizer.vocab_size for i in ids)
        assert tokenizer.decode(ids) == text
    for text in ["Καλημέρα κόσμε! 42 + 58 = 100", "emoji: 🚀✨ café naïve", "", "a"]:
        ids = tokenizer.encode(text)
        assert tokenizer.decode(ids) == text


def test_digits_are_single_tokens(tokenizer):
    text = "1234567890 47+38=85 #### 2048"
    ids = tokenizer.encode(text)
    decoded_pieces = [tokenizer.decode([i]) for i in ids]
    # Every digit character must be its own token (byte id 48..57).
    digit_pieces = [p for p in decoded_pieces if p.isdigit()]
    assert len(digit_pieces) == 20
    assert all(len(p) == 1 for p in digit_pieces)
    digit_ids = {p_id for p_id, p in zip(ids, decoded_pieces) if p.isdigit()}
    assert digit_ids == set(range(ord("0"), ord("9") + 1))


def test_digit_count_matches_chars(tokenizer):
    text = "1 2 3 45 67 890"
    ids = tokenizer.encode(text)
    digit_tokens = [i for i in ids if 48 <= i <= 57]
    assert len(digit_tokens) == sum(c.isdigit() for c in text)


def test_merges_compress_repeated_text(tokenizer):
    sample = SAMPLE_TEXTS[0] * 5
    ids = tokenizer.encode(sample)
    raw_bytes = len(sample.encode("utf-8"))
    assert len(ids) < raw_bytes  # merges actually compress


def test_specials_roundtrip(tokenizer):
    ids = [tokenizer.bos_id] + tokenizer.encode("hello") + [tokenizer.eos_id]
    assert tokenizer.decode(ids, skip_special=True) == "hello"
    assert tokenizer.decode(ids) == "<|bos|>hello<|eos|>"
    assert tokenizer.encode("hello", add_bos=True, add_eos=True) == [
        tokenizer.bos_id,
        *tokenizer.encode("hello"),
        tokenizer.eos_id,
    ]


def test_save_load(tmp_path, tokenizer):
    p = tmp_path / "tok.json"
    tokenizer.save(p)
    loaded = BPETokenizer.load(p)
    text = CODE_TEXT + " 12345 + 67890 = 80235"
    assert loaded.encode(text) == tokenizer.encode(text)
    assert loaded.decode(loaded.encode(text)) == text
    assert loaded.special_to_id == tokenizer.special_to_id
    data = json.loads(p.read_text(encoding="utf-8"))
    assert len(data["merges"]) == 360 - 256


def test_deterministic_training():
    texts = list(SAMPLE_TEXTS) * 10
    a = BPETokenizer.train(iter(texts), vocab_size=320, max_chars=1_000_000)
    b = BPETokenizer.train(iter(texts), vocab_size=320, max_chars=1_000_000)
    assert a.merges == b.merges


def test_undersized_corpus_raises():
    with pytest.raises(RuntimeError):
        BPETokenizer.train(iter(["abc abc abc"]), vocab_size=500, max_chars=1000)
