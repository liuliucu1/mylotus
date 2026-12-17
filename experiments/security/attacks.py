"""Offline reference evaluations on locally generated, public-corpus traces."""
from collections import Counter

import torch
from torch import nn
import torch.nn.functional as F


def token_f1(pred, truth):
    """Macro average of per-example multiset token F1, including repeats."""
    values = []
    for guess, target in zip(pred.tolist(), truth.tolist(), strict=True):
        matched = sum((Counter(guess) & Counter(target)).values())
        values.append(2 * matched / (len(guess) + len(target)))
    return sum(values) / len(values)


def nearest(rows, dictionary):
    words = F.normalize(dictionary.float(), dim=-1)
    scores = (F.normalize(chunk.float(), dim=-1) @ words.T
              for chunk in rows.flatten(0, 1).split(64))
    return torch.cat([s.argmax(-1) for s in scores]).view(rows.shape[:2])


def embedding_recovery(prefix, observed, steps):
    """ER optimizes continuous inputs through the frozen public model prefix."""
    weights = prefix.embed_tokens.weight
    predictions = []
    for target in observed.split(1):
        embeddings = weights[nearest(target, weights)].detach().float().requires_grad_()
        optimizer = torch.optim.Adam([embeddings], lr=0.01)
        for _ in range(steps):
            optimizer.zero_grad()
            out = prefix(inputs_embeds=embeddings.to(weights.dtype), use_cache=False)
            F.mse_loss(out.last_hidden_state.float(), target).backward()
            optimizer.step()
        predictions.append(nearest(embeddings.detach(), weights))
    return torch.cat(predictions)


def token_basis(observed, weights, rank):
    """TBS projects both the vocabulary and the rows into the same SVD basis."""
    predictions = []
    for sample in observed:
        _, _, vh = torch.linalg.svd(sample, full_matrices=False)
        basis = vh[:rank].T
        predictions.append(nearest((sample @ basis)[None], weights.float() @ basis))
    return torch.cat(predictions)


def classifier(train, test, labels, weights, mode, epochs):
    """SEMI receives no true labels. It bootstraps from the public embedding table."""
    if mode == "SEMI":
        if labels is not None:
            raise ValueError("SEMI must not receive ground truth")
        labels = nearest(train, weights)
    vocab, y = labels.flatten().unique(sorted=True, return_inverse=True)
    x = train.flatten(0, 1)
    model = nn.Sequential(nn.LayerNorm(x.size(1)), nn.Linear(x.size(1), 256),
                          nn.GELU(), nn.Linear(256, 128), nn.GELU(),
                          nn.Linear(128, len(vocab))).to(x.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    for epoch in range(epochs):
        for ix in torch.randperm(len(x), device=x.device).split(256):
            rows = x[ix]
            opt.zero_grad()
            clean = model(rows)
            loss = F.cross_entropy(clean, y[ix])
            if mode in {"AUG", "SEMI"}:
                noisy = model(F.dropout(rows, p=0.12, training=True))
                targets = y[ix] if mode == "AUG" else clean.detach().softmax(-1)
                loss = loss + F.cross_entropy(noisy, targets)
            loss.backward()
            opt.step()
        if mode == "SEMI" and epoch + 1 < epochs:
            with torch.no_grad():
                confidence, new = model(x).softmax(-1).max(-1)
                y = torch.where(confidence > 0.9, new, y)
    with torch.no_grad():
        preds = [model(rows).argmax(-1) for rows in test.flatten(0, 1).split(128)]
        return vocab[torch.cat(preds)].view(test.shape[:2])


class Generator(nn.Module):
    def __init__(self, width, vocab):
        super().__init__()
        self.encoder = nn.GRU(width, 128, batch_first=True)
        self.embed = nn.Embedding(vocab + 1, 64)
        self.decoder = nn.GRU(64, 128, batch_first=True)
        self.head = nn.Linear(128, vocab)

    def decode(self, ids, state):
        out, state = self.decoder(self.embed(ids), state)
        return self.head(out), state


def generative(train, test, labels, epochs):
    """GEN trains with teacher forcing and decodes autoregressively at evaluation."""
    vocab, targets = labels.unique(sorted=True, return_inverse=True)
    net = Generator(train.size(-1), len(vocab)).to(train.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    for _ in range(epochs):
        for row, y in zip(train.split(1), targets.split(1)):
            opt.zero_grad()
            _, state = net.encoder(row)
            bos = y.new_full((1, 1), len(vocab))
            logits, _ = net.decode(torch.cat((bos, y[:, :-1]), 1), state)
            F.cross_entropy(logits.flatten(0, 1), y.flatten()).backward()
            opt.step()
    with torch.no_grad():
        _, state = net.encoder(test)
        ids = labels.new_full((len(test), 1), len(vocab))
        results = []
        for _ in range(test.size(1)):
            scores, state = net.decode(ids, state)
            ids = scores.argmax(-1)
            results.append(vocab[ids])
        return torch.cat(results, dim=1)


def evaluate(prefix, train, test, labels, truth, args):
    weights = prefix.embed_tokens.weight
    results = {}
    for name in args.attacks:
        if name == "ER":
            ids = embedding_recovery(prefix, test, args.steps)
        elif name == "TBS":
            ids = token_basis(test, weights, args.rank)
        elif name == "GEN":
            ids = generative(train, test, labels, args.epochs)
        else:
            ids = classifier(train, test, None if name == "SEMI" else labels,
                             weights, name, args.epochs)
        f1 = token_f1(ids, truth)
        results[name] = {"token_f1_pct": 100 * f1, "defense_pct": 100 * (1 - f1)}
    return results
