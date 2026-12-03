import torch
import torch.nn.functional as F


def class_weights(labels, num_labels, power):
    # Copy array-like inputs so pandas' read-only NumPy views do not create
    # non-writable tensors (the counts are tiny, so the copy is negligible).
    counts = torch.bincount(torch.tensor(labels), minlength=num_labels).float().clamp_min(1)
    w = (counts.sum() / counts) ** power
    return w / w.mean()


def consistency_loss(logits, group):
    # Mean KL from each form's distribution to its prompt's mean distribution.
    logp = F.log_softmax(logits, -1)
    p = logp.exp()
    n = int(group.max()) + 1
    mean = torch.zeros(n, p.size(1), device=p.device).index_add_(0, group, p)
    mean = mean / torch.bincount(group, minlength=n).unsqueeze(1)
    return (p * (logp - mean.clamp_min(1e-8).log()[group])).sum(-1).mean()


def unsafe_as_safe_loss(logits, labels):
    # -log(1 - p_safe) on unsafe rows, computed stably in log space.
    unsafe = logits[labels > 0]
    if len(unsafe) == 0:
        return logits.new_zeros(())
    return (torch.logsumexp(unsafe, -1) - torch.logsumexp(unsafe[:, 1:], -1)).mean()


class Objective(torch.nn.Module):
    def __init__(self, weight=None, label_smoothing=0.0, consistency_weight=0.0, usr_weight=0.0):
        super().__init__()
        self.register_buffer("weight", weight)
        self.label_smoothing = label_smoothing
        self.consistency_weight = consistency_weight
        self.usr_weight = usr_weight

    def forward(self, logits, labels, group):
        logits = logits.float()
        loss = F.cross_entropy(logits, labels, weight=self.weight, label_smoothing=self.label_smoothing)
        if self.consistency_weight:
            loss = loss + self.consistency_weight * consistency_loss(logits, group)
        if self.usr_weight:
            loss = loss + self.usr_weight * unsafe_as_safe_loss(logits, labels)
        return loss
