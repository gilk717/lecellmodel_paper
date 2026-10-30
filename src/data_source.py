
import torch
from dataset import build_dataloader


def extract_X_and_batch(batch):
    """Extract X, batch_ids, and cell_type_ids from batch.

    Returns (X, batch_ids, cell_type_ids).
    cell_type_ids is None if conditional adversary is disabled.
    """
    cell_type_ids = None

    if isinstance(batch, dict):
        # ---- X ----
        X = batch.get("X", None)
        if X is None:
            # fallback: first 2D tensor
            for v in batch.values():
                if torch.is_tensor(v) and v.ndim == 2:
                    X = v
                    break
        if X is None:
            raise ValueError(
                f"Could not find X in batch dict keys={list(batch.keys())}"
            )

        # ---- batch ids ----
        b = None
        for key in ("batch", "batch_index", "batch_indices", "batch_id"):
            if key in batch and batch[key] is not None:
                b = batch[key]
                break

        if b is None:
            b = torch.zeros((X.shape[0],), dtype=torch.long, device=X.device)
        else:
            # scvi often gives shape (B, 1) or float
            b = b.view(-1).to(dtype=torch.long)

        # ---- cell type ids (from scvi labels_key) ----
        if "labels" in batch and batch["labels"] is not None:
            cell_type_ids = batch["labels"].view(-1).to(dtype=torch.long)

        return X, b, cell_type_ids

    if isinstance(batch, (tuple, list)):
        X = batch[0]
        if len(batch) >= 2 and batch[1] is not None:
            b = batch[1].view(-1).to(dtype=torch.long)
        else:
            b = torch.zeros((X.shape[0],), dtype=torch.long, device=X.device)
        if len(batch) >= 3 and batch[2] is not None:
            cell_type_ids = batch[2].view(-1).to(dtype=torch.long)
        return X, b, cell_type_ids

    # raw tensor batch
    X = batch
    b = torch.zeros((X.shape[0],), dtype=torch.long, device=X.device)
    return X, b, cell_type_ids


class BatchSource:
    """
    Wraps an AnnDataLoader, yielding (X_batch, batch_ids, cell_type_ids)
    as torch tensors on `device`.
    cell_type_ids is None if conditional adversary is disabled.
    """

    def __init__(
        self, *, adata, cfg, shuffle: bool, device: torch.device
    ):
        self.adata = adata
        self.cfg = cfg
        self.shuffle = shuffle
        self.device = device
        self.bs = cfg.train.batch_size
        self.use_cell_types = (cfg.adversary.enabled and cfg.adversary.conditional)

        self._loader = None

        self.n_obs = int(adata.n_obs)
        self.steps = None

    def __len__(self):
        if self.steps is None:
            self._loader = build_dataloader(self.adata, self.cfg, shuffle=self.shuffle)
            self.steps = len(self._loader)
        return self.steps

    def __iter__(self):
        # Build loader lazily so adata_eval vs adata can reuse this class
        if self._loader is None:
            self._loader = build_dataloader(self.adata, self.cfg, shuffle=self.shuffle)

        for batch in self._loader:
            X_batch, batch_ids, cell_type_ids = extract_X_and_batch(batch)
            ct = None
            if cell_type_ids is not None and self.use_cell_types:
                ct = cell_type_ids.to(self.device, non_blocking=True)
            yield (
                X_batch.to(self.device, non_blocking=True),
                batch_ids.to(self.device, non_blocking=True),
                ct,
            )
