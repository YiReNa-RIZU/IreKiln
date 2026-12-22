"""Element-wise losses, averaged across valid elements (not samples)."""


def masked_mean(value, mask=None):
    if mask is None:
        return value.mean()
    mask = mask.expand_as(value)
    return value.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def masked_mse(pred, target, mask=None):
    return masked_mean((pred.float() - target.float()).square(), mask)


def masked_l1(pred, target, mask=None):
    return masked_mean((pred.float() - target.float()).abs(), mask)
