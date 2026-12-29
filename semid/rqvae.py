"""A small RQ-VAE, the tokenizer TIGER uses. Deliberately has no anti-collapse
tricks beyond k-means initialisation, so that collapse can be observed."""
import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans

from . import codes


def mlp(sizes):
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


def quantise(z, books):
    """Returns the quantised vector, the codes and the codebook+commitment loss."""
    residual, total, picked, loss = z, 0, [], 0
    for book in books:
        code = torch.cdist(residual, book.weight).argmin(1)
        e = book(code)
        loss = loss + ((e - residual.detach()) ** 2).sum(1).mean() \
            + 0.25 * ((residual - e.detach()) ** 2).sum(1).mean()
        total = total + e
        residual = residual - e.detach()
        picked.append(code)
    return z + (total - z).detach(), picked, loss


def build(emb, k=256, levels=3, seed=0, epochs=3000, batch=1024, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    x = torch.tensor(emb, device=device)
    enc = mlp([x.shape[1], 512, 256, 128, 32]).to(device)
    dec = mlp([32, 128, 256, 512, x.shape[1]]).to(device)
    books = nn.ModuleList([nn.Embedding(k, 32) for _ in range(levels)]).to(device)
    with torch.no_grad():                         # k-means initialisation
        r = enc(x).cpu().numpy()
        for level, book in enumerate(books):
            km = KMeans(k, n_init=1, max_iter=20, random_state=seed + level).fit(r)
            book.weight.copy_(torch.from_numpy(km.cluster_centers_))
            r = r - km.cluster_centers_[km.labels_]
    opt = torch.optim.AdamW([*enc.parameters(), *dec.parameters(), *books.parameters()], lr=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(x), device=device).split(batch):
            z = enc(x[idx])
            q, _, vq = quantise(z, books)
            loss = ((dec(q) - x[idx]) ** 2).sum(1).mean() + vq
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        _, picked, _ = quantise(enc(x), books)
    return codes.resolve_by_index([c.cpu().numpy() for c in picked])
