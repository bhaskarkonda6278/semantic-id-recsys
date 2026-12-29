import itertools

import numpy as np
import pytest
import torch

from semid import codes, data, metrics
from semid.model import EncoderDecoder, Model, Trie, Vocab, beam_search


def small():
    _, emb = data.demo(n_items=60)
    return codes.build(emb, k=4, levels=3)


def test_ids_are_unique():
    ids = small()
    assert len({tuple(r) for r in ids}) == len(ids)


def test_shuffle_keeps_group_sizes():
    ids = small()
    assert sorted(map(tuple, codes.shuffle(ids, 1))) == sorted(map(tuple, ids))


def test_balanced_respects_capacity():
    _, emb = data.demo(n_items=97)
    labels, _ = codes.cluster(emb, 8, balanced=True, seed=0)
    assert np.bincount(labels, minlength=8).max() <= 13


def test_beam_search_matches_brute_force():
    """With a beam as wide as the catalogue, beam search must equal scoring every item."""
    torch.manual_seed(0)
    ids = small()
    vocab, trie = Vocab(ids), Trie(ids)
    model = Model(vocab.size, ids.shape[1], d=32, layers=1).eval()
    histories = [vocab.encode([1, 2, 3]), vocab.encode([4])]
    top, _ = beam_search(model, histories, trie, vocab, len(ids), "cpu")
    for u, h in enumerate(histories):
        scores = np.zeros(len(ids))
        prefixes = {}
        for item, row in enumerate(ids):
            seq = list(h)
            for level, code in enumerate(row):
                allowed = sorted({int(r[level]) for r in ids if tuple(r[:level]) == tuple(row[:level])})
                key = tuple(seq)
                if key not in prefixes:
                    with torch.no_grad():
                        prefixes[key] = model(torch.tensor([seq]))[0, -1]
                logits = prefixes[key][[vocab.offsets[level] + c for c in allowed]]
                scores[item] += float(logits.log_softmax(0)[allowed.index(int(code))])
                seq.append(vocab.tokens[item][level])
        assert top[u, :5].tolist() == np.argsort(-scores)[:5].tolist()


def test_metrics():
    out = metrics.summarise([[5, 7], [1, 2]], [7, 9], popular={7})
    assert out["popular"]["recall@10"] == 1.0 and out["rare"]["recall@10"] == 0.0
    assert abs(out["all"]["ndcg@10"] - 0.5 / np.log2(3)) < 1e-9


def test_depth_shuffle_keeps_the_tree():
    ids = small()
    for level in (1, 2, 3):
        out = codes.shuffle_from(ids, level, 1)
        assert sorted(map(tuple, out)) == sorted(map(tuple, ids))       # same tree
        assert (out[:, :level - 1] == ids[:, :level - 1]).all()          # upper codes untouched
    assert (codes.shuffle_from(ids, 2, 1) != ids).any()


def test_relocation_gives_unique_ids_without_extra_code():
    _, emb = data.demo(n_items=80)
    ids = codes.build(emb, k=16, levels=3, collision="reloc")
    plain = codes.build(emb, k=16, levels=3)
    assert ids.shape[1] == 3 and len({tuple(r) for r in ids}) == len(ids)
    assert (ids[:, :2] == plain[:, :2]).all()


def test_level_mask_matches_the_old_flags():
    _, emb = data.demo(n_items=80)
    for flag in (False, True):
        assert (codes.build(emb, 8, 3, flag) == codes.build(emb, 8, 3, (flag,) * 3)).all()


@pytest.mark.parametrize("cls", [Model, EncoderDecoder])
@pytest.mark.parametrize("alpha", [0.0, 0.3])
def test_both_models_and_rescoring_return_real_items(cls, alpha):
    torch.manual_seed(0)
    ids = small()
    vocab, trie = Vocab(ids), Trie(ids)
    model = cls(vocab.size, ids.shape[1], d=32, layers=1).eval()
    histories = [vocab.encode([1, 2, 3]), vocab.encode([4])]
    top, _ = beam_search(model, histories, trie, vocab, len(ids), "cpu", alpha)
    for row in top.tolist():                                             # full beam: every item once
        assert sorted(row) == list(range(len(ids)))


def test_encoder_decoder_beam_search_matches_brute_force():
    torch.manual_seed(1)
    ids = small()
    vocab, trie = Vocab(ids), Trie(ids)
    model = EncoderDecoder(vocab.size, ids.shape[1], d=32, layers=1).eval()
    history = vocab.encode([1, 2, 3])
    top, _ = beam_search(model, [history], trie, vocab, len(ids), "cpu")
    x = torch.tensor([history])
    scores = np.zeros(len(ids))
    with torch.no_grad():
        memory = model.encode(x)
        for item, row in enumerate(ids):
            y = [1]
            for level, code in enumerate(row):
                allowed = sorted({int(r[level]) for r in ids if tuple(r[:level]) == tuple(row[:level])})
                out = model.decode(torch.tensor([y]), memory, x == 0)[0, -1] @ model.tok.weight.T
                logp = out[[vocab.offsets[level] + c for c in allowed]].log_softmax(0)
                scores[item] += float(logp[allowed.index(int(code))])
                y.append(vocab.tokens[item][level])
    assert top[0, :5].tolist() == np.argsort(-scores)[:5].tolist()
