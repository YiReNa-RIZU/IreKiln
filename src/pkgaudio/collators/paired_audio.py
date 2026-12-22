from ..io import pad_waves


class PairedAudioCollator:
    def __call__(self, batch):
        if any(item["source"].shape != item["target"].shape for item in batch):
            raise ValueError("Transformed source and target must have matching shapes")
        source, lengths = pad_waves([item["source"] for item in batch])
        target, _ = pad_waves([item["target"] for item in batch])
        return {"source": source, "target": target, "lengths": lengths}
