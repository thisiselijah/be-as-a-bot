"""Train / val / test split by hashed sample id (captcha_dataset.split_samples)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from captcha_dataset import sample_id, split_of, split_samples  # noqa: E402


def fake(n, label="ABCD"):
    return [(Path(f"{label.lower()}_{i:08x}.png"), label) for i in range(n)]


def test_split_is_disjoint_complete_and_roughly_sized():
    data = fake(4000)
    train, val, test = split_samples(data)
    names = [set(p for p, _ in s) for s in (train, val, test)]
    assert not (names[0] & names[1]) and not (names[0] & names[2]) and not (names[1] & names[2])
    assert len(train) + len(val) + len(test) == len(data)
    for part, frac in ((train, 0.70), (val, 0.15), (test, 0.15)):
        assert abs(len(part) / len(data) - frac) < 0.03


def test_split_is_deterministic_and_seeded():
    data = fake(500)
    assert split_samples(data) == split_samples(list(data))
    assert split_samples(data) != split_samples(data, seed=1)


def test_fixing_a_label_keeps_the_split():
    assert sample_id(Path("desi_7ca43fab.png")) == "7ca43fab"
    assert split_of(Path("desi_7ca43fab.png")) == split_of(Path("fesi_7ca43fab.png"))
    before = [split_of(p) for p, _ in fake(300, "ABCD")]
    after = [split_of(p) for p, _ in fake(300, "WXYZ")]  # every label changed, same ids
    assert before == after


def test_adding_images_never_moves_existing_ones():
    small, big = fake(300), fake(1000)
    assert [split_of(p) for p, _ in small] == [split_of(p) for p, _ in big[:300]]
