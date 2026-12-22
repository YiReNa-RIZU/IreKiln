"""学習用のサンプラー。どれも seed + epoch で順序が決まるので、学習再開時に同じ順序を作り直せる。

EpochRandomSampler   普通のシャッフル（固定 batch_size のとき）
LengthBatchSampler   長さの近いサンプルをまとめる動的 batch（Dataset.build_batch_sampler から返す）
EvenRankBatchSampler 動的 batch のとき、全 rank の反復回数をそろえる（BaseEngine が自動で包む）
"""

import itertools
import logging

import torch
from torch.utils.data import Sampler

logger = logging.getLogger(__name__)


class EpochRandomSampler(Sampler):
    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed + self.epoch)
        return iter(torch.randperm(len(self.dataset), generator=gen).tolist())

    def __len__(self):
        return len(self.dataset)


class LengthBatchSampler(Sampler):
    """長さ順に並べて貪欲に詰める。各 batch の長さは max_batch_length 以下、サンプル数は max_batch_size 以下。

    lengths の単位は自由（秒、フレーム数など）。max_batch_length も同じ単位で渡す。
    count_padding=True : padding 後の長さで数える（最長サンプル x サンプル数）。波形をそのまま扱うモデル向け。
    count_padding=False: 各サンプルの長さの合計で数える（AuK の DynamicBatchSampler と同じ）。
    batch の順序は epoch ごとに seed + epoch でシャッフルする。
    """

    batch_size = None
    drop_last = True

    def __init__(
        self, lengths, max_batch_length, max_batch_size, seed, count_padding=True
    ):
        self.seed = seed
        self.epoch = 0
        self.batches = []
        batch_indices, total_length = [], 0.0
        for i in sorted(range(len(lengths)), key=lengths.__getitem__):
            sample_length = lengths[i]
            if sample_length > max_batch_length:
                raise ValueError(
                    f"サンプル {i} の長さ {sample_length:.2f} が max_batch_length を超えています"
                )
            batch_cost = (
                sample_length * (len(batch_indices) + 1)
                if count_padding
                else total_length + sample_length
            )
            if batch_indices and (
                len(batch_indices) >= max_batch_size or batch_cost > max_batch_length
            ):
                self.batches.append(batch_indices)
                batch_indices, total_length = [], 0.0
            batch_indices.append(i)
            total_length += sample_length
        if batch_indices:
            self.batches.append(batch_indices)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        gen = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(self.batches), generator=gen).tolist()
        return (self.batches[i] for i in order)

    def __len__(self):
        return len(self.batches)


class EvenRankBatchSampler(Sampler):
    """末尾の数 batch を捨てて、各 rank の反復回数を同じにする。"""

    batch_size = None
    drop_last = True

    def __init__(self, sampler, world_size):
        self.sampler = sampler
        self.batch_limit = len(sampler) // world_size * world_size
        if self.batch_limit != len(sampler):
            logger.info(
                f"各 epoch で末尾の動的 batch を {len(sampler) - self.batch_limit} 個捨てます"
            )

    def set_epoch(self, epoch):
        if hasattr(self.sampler, "set_epoch"):
            self.sampler.set_epoch(epoch)

    def __iter__(self):
        return itertools.islice(self.sampler, self.batch_limit)

    def __len__(self):
        return self.batch_limit
