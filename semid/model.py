"""Small decoder-only Transformer over semantic-ID tokens, plus beam search."""
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_ITEMS = 20


class Model(nn.Module):
    def __init__(self, vocab, id_len, d=128, heads=4, layers=4, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Embedding(1 + (MAX_ITEMS + 1) * id_len, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, "gelu",
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, x):
        n = x.shape[1]
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=x.device), 1)
        h = self.tok(x) + self.pos(torch.arange(n, device=x.device))
        return self.norm(self.body(h, mask=causal)) @ self.tok.weight.T


class EncoderDecoder(nn.Module):
    """TIGER's shape: encode the history, decode the next item's codes."""

    def __init__(self, vocab, id_len, d=128, heads=4, layers=4, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab, d, padding_idx=0)
        self.pos = nn.Embedding(1 + MAX_ITEMS * id_len, d)
        self.out_pos = nn.Embedding(id_len + 1, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, "gelu", batch_first=True, norm_first=True)
        dec = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout, "gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, nn.LayerNorm(d), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(dec, layers, nn.LayerNorm(d))
        for table in (self.tok, self.pos, self.out_pos):
            nn.init.normal_(table.weight, std=0.02)

    def encode(self, x):
        h = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))
        return self.encoder(h, src_key_padding_mask=x == 0)

    def decode(self, y, memory, hidden):
        n = y.shape[1]
        causal = torch.triu(torch.ones(n, n, dtype=torch.bool, device=y.device), 1)
        h = self.tok(y) + self.out_pos(torch.arange(n, device=y.device))
        return self.decoder(h, memory, tgt_mask=causal, memory_key_padding_mask=hidden)


def pad(rows, device):
    n = max(len(r) for r in rows)
    return torch.tensor([r + [0] * (n - len(r)) for r in rows], device=device)


class Vocab:
    """Maps items to tokens. 0 = padding, 1 = start, then one range per level."""

    def __init__(self, ids):
        self.sizes = [int(ids[:, l].max()) + 1 for l in range(ids.shape[1])]
        self.offsets = [2 + sum(self.sizes[:l]) for l in range(len(self.sizes))]
        self.size = 2 + sum(self.sizes)
        self.tokens = [[int(c) + self.offsets[l] for l, c in enumerate(row)] for row in ids]

    def encode(self, items):
        return [1] + [t for i in items[-MAX_ITEMS:] for t in self.tokens[i]]


class Trie:
    """Which codes may follow each prefix. path[item, l] = node after l+1 codes."""

    def __init__(self, ids):
        n, depth = ids.shape
        self.tables, self.sizes, self.path = [], [], torch.zeros(n, depth, dtype=torch.long)
        parent = [0] * n
        for level in range(depth):
            leaf, nodes, child = level == depth - 1, {}, []
            for item in range(n):
                key = (parent[item], int(ids[item, level]))
                child.append(item if leaf else nodes.setdefault(key, len(nodes)))
            table = torch.full((max(parent) + 1, int(ids[:, level].max()) + 1), -1)
            table[torch.tensor(parent), torch.from_numpy(ids[:, level])] = torch.tensor(child)
            self.tables.append(table)
            under = torch.bincount(torch.tensor(child), minlength=n).float()   # items per child
            self.sizes.append(torch.where(table >= 0, under[table.clamp(min=0)], torch.ones_like(under[:1])))
            self.path[:, level] = torch.tensor(child)
            parent = child


def _split(t, heads):
    return t.view(t.shape[0], t.shape[1], heads, -1).transpose(1, 2)


def _feed_forward(layer, h):
    return h + layer.linear2(layer.activation(layer.linear1(layer.norm2(h))))


def _encode(model, x, lengths):
    """One pass over the padded histories. Returns the output state at each user's
    last token and every layer's keys and values, so beams can reuse them."""
    h = model.tok(x) + model.pos(torch.arange(x.shape[1], device=x.device))
    cache = []
    for layer in model.body.layers:
        attn = layer.self_attn
        q, k, v = (_split(t, attn.num_heads) for t in
                   F.linear(layer.norm1(h), attn.in_proj_weight, attn.in_proj_bias).chunk(3, -1))
        cache.append((k, v))
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        h = _feed_forward(layer, h + attn.out_proj(a.transpose(1, 2).flatten(2)))
    rows = torch.arange(len(x), device=x.device)
    return model.norm(h[rows, lengths - 1]), cache


def _step(model, token, position, cache, new, visible):
    """Add one token to every beam. The history keys are shared by a user's beams;
    only the keys of the generated tokens (`new`) are kept per beam."""
    B, W = token.shape
    h = model.tok(token) + model.pos(position)[:, None]               # B, W, d
    for i, layer in enumerate(model.body.layers):
        attn = layer.self_attn
        heads = attn.num_heads
        q, k, v = F.linear(layer.norm1(h), attn.in_proj_weight, attn.in_proj_bias).chunk(3, -1)
        q = q.view(B, W, heads, -1)
        k, v = k.view(B, W, 1, heads, -1), v.view(B, W, 1, heads, -1)
        if new[i] is not None:
            k, v = torch.cat([new[i][0], k], 2), torch.cat([new[i][1], v], 2)
        new[i] = (k, v)
        hk, hv = cache[i]                                             # B, heads, L, dh
        scale = q.shape[-1] ** -0.5
        old = torch.einsum("bwhd,bhld->bwhl", q, hk).masked_fill(~visible[:, None, None], float("-inf"))
        own = torch.einsum("bwhd,bwnhd->bwhn", q, k)
        p = (torch.cat([old, own], -1) * scale).softmax(-1)
        L = hk.shape[2]
        a = (torch.einsum("bwhl,bhld->bwhd", p[..., :L], hv)
             + torch.einsum("bwhn,bwnhd->bwhd", p[..., L:], v))
        h = _feed_forward(layer, h + attn.out_proj(a.flatten(2)))
    return model.norm(h)


@torch.no_grad()
def beam_search(model, histories, trie, vocab, beams, device, alpha=0.0):
    """Best items per user (-1 = empty slot) and the trie nodes kept at each level.
    The model must be in eval mode (no dropout).
    alpha > 0 lowers the pruning score of branches holding many items (alpha < 0
    raises it); the reported scores stay the model's own."""
    assert not model.training
    B = len(histories)
    lengths = torch.tensor([len(h) for h in histories], device=device)
    x = pad(histories, device)
    encdec = isinstance(model, EncoderDecoder)
    if encdec:
        memory = model.encode(x).repeat_interleave(beams, 0)
        hidden = (x == 0).repeat_interleave(beams, 0)
        prefix = x.new_ones(B, beams, 1)
    else:
        last, cache = _encode(model, x, lengths)
        visible = torch.arange(x.shape[1], device=device) < lengths[:, None]
        states = last[:, None].expand(B, beams, -1)
        new = [None] * len(model.body.layers)
    score = torch.full((B, beams), -1e9, device=device)
    score[:, 0] = 0
    node = torch.zeros(B, beams, dtype=torch.long, device=device)
    rows = torch.arange(B, device=device)[:, None]
    token, kept = None, []
    for level, table in enumerate(trie.tables):
        table = table.to(device)
        if encdec:
            states = model.decode(prefix.flatten(0, 1), memory, hidden)[:, -1].view(B, beams, -1)
        elif level:
            states = _step(model, token, lengths + level - 1, cache, new, visible)
        start = vocab.offsets[level]
        logits = states @ model.tok.weight[start:start + table.shape[1]].T
        allowed = table[node] >= 0
        logp = logits.masked_fill(~allowed, -1e9).log_softmax(-1).masked_fill(~allowed, -1e9)
        total = (score[..., None] + logp).flatten(1)
        if alpha:
            size = trie.sizes[level].to(device)[node].flatten(1)
            best = (total - alpha * size.log()).topk(beams, 1).indices
            score = total.gather(1, best)
        else:
            score, best = total.topk(beams, 1)
        parent, code = best // table.shape[1], best % table.shape[1]
        node = table[node[rows, parent], code]
        valid = (score > -1e8) & (node >= 0)
        score = score.masked_fill(~valid, -1e9)
        kept.append(node.masked_fill(~valid, -1).cpu())
        node = node.clamp(min=0)
        token = code + start
        if encdec:
            prefix = torch.cat([prefix[rows, parent], token[..., None]], 2)
        else:
            new = [None if c is None else (c[0][rows, parent], c[1][rows, parent]) for c in new]
    return kept[-1], kept
