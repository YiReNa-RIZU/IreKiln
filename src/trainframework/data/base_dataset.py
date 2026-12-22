from abc import ABC, abstractmethod

from torch.utils.data import Dataset


class BaseDataset(Dataset, ABC):
    def __init__(self, transform=None):
        self.transform = transform

    @abstractmethod
    def load_sample(self, index):
        """Read one unaugmented sample."""

    def __getitem__(self, index):
        sample = self.load_sample(index)
        return sample if self.transform is None else self.transform(sample)
