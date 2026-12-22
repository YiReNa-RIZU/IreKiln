import torch


def estimate_length(transform, length):
    """Length-changing transforms must provide a deterministic upper bound in the input unit."""
    estimate = getattr(transform, "estimate_length", None)
    return length if estimate is None else estimate(length)


class Compose:
    def __init__(self, transforms):
        self.transforms = tuple(transforms)

    def __call__(self, sample):
        for transform in self.transforms:
            sample = transform(sample)
        return sample

    def estimate_length(self, length):
        for transform in self.transforms:
            length = estimate_length(transform, length)
        return length


class RandomApply:
    def __init__(self, transform, p=0.5):
        if not 0 <= p <= 1:
            raise ValueError("p must be in [0, 1]")
        self.transform = transform
        self.p = p

    def __call__(self, sample):
        if torch.rand(()).item() < self.p:
            return self.transform(sample)
        return sample

    def estimate_length(self, length):
        if self.p == 0:
            return length
        transformed_length = estimate_length(self.transform, length)
        return transformed_length if self.p == 1 else max(length, transformed_length)
