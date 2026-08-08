from __future__ import annotations

import json
import itertools
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import v2


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
DEFAULT_SPLIT_SEED = 1234
SPATIAL_SPLIT_VERSION = "overlap_components_v1"
_TILE_COORDINATE_PATTERN = re.compile(r"(?:^|_)y(?P<y>\d+)_x(?P<x>\d+)(?:[_.]|$)")


def seed_data_worker(worker_id: int) -> None:
    """Seed Python/NumPy explicitly from PyTorch's deterministic worker seed."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def data_loader_generator(seed: int, stream: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(int(seed) + int(stream) * 1_000_003)


class BalancedBatchSampler(Sampler[list[int]]):
    """Seeded binary batches with an exact 50/50 class ratio."""

    def __init__(self, labels: Sequence[int], batch_size: int, seed: int) -> None:
        self.labels = [int(label) for label in labels]
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        if self.batch_size < 2:
            raise ValueError("BalancedBatchSampler requires batch_size >= 2.")
        if self.batch_size % 2:
            raise ValueError("BalancedBatchSampler requires an even batch_size.")
        if not self.labels:
            raise ValueError("BalancedBatchSampler requires at least one sample.")

        self._num_batches = math.ceil(len(self.labels) / self.batch_size)
        counts = {label: self.labels.count(label) for label in set(self.labels)}
        if set(counts) != {0, 1}:
            raise ValueError("BalancedBatchSampler requires binary labels 0 and 1.")

    def __len__(self) -> int:
        return self._num_batches

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = int(seed)
        self.epoch = 0

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        by_class = {
            label: [index for index, value in enumerate(self.labels) if value == label]
            for label in (0, 1)
        }
        per_class = self.batch_size // 2
        draws_per_class = self._num_batches * per_class

        def draw(indices: list[int]) -> list[int]:
            draws: list[int] = []
            while len(draws) < draws_per_class:
                cycle = indices.copy()
                rng.shuffle(cycle)
                draws.extend(cycle[: draws_per_class - len(draws)])
            return draws

        streams = {label: draw(indices) for label, indices in by_class.items()}
        batches = []
        for batch_index in range(self._num_batches):
            start = batch_index * per_class
            end = start + per_class
            batch = streams[0][start:end] + streams[1][start:end]
            rng.shuffle(batch)
            batches.append(batch)
        rng.shuffle(batches)
        yield from batches


@dataclass(frozen=True)
class TileRecord:
    image_id: int
    file_name: str
    image_path: Path
    label: int
    width: int
    height: int
    split: str


@dataclass(frozen=True)
class AugmentationConfig:
    enabled: bool = False
    hflip_p: float = 0.5
    vflip_p: float = 0.5
    rotate90: bool = True
    color_jitter_strength: float = 0.2

    def as_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "hflip_p": self.hflip_p,
            "vflip_p": self.vflip_p,
            "rotate90": self.rotate90,
            "color_jitter_strength": self.color_jitter_strength,
        }


def _transpose_image(image: Image.Image, k: int) -> Image.Image:
    if k == 1:
        return image.transpose(Image.Transpose.ROTATE_90)
    if k == 2:
        return image.transpose(Image.Transpose.ROTATE_180)
    if k == 3:
        return image.transpose(Image.Transpose.ROTATE_270)
    return image


def apply_train_augmentation(
    image: Image.Image,
    mask: np.ndarray | None,
    config: AugmentationConfig,
) -> tuple[Image.Image, np.ndarray | None]:
    if not config.enabled:
        return image, mask
    if torch.rand(()) < config.hflip_p:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if mask is not None:
            mask = np.fliplr(mask).copy()
    if torch.rand(()) < config.vflip_p:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if mask is not None:
            mask = np.flipud(mask).copy()
    if config.rotate90:
        k = int(torch.randint(0, 4, ()).item())
        image = _transpose_image(image, k)
        if mask is not None and k:
            mask = np.rot90(mask, k=k).copy()
    return image, mask


def make_image_transform(
    img_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    augment: bool = False,
    color_jitter_strength: float = 0.2,
) -> v2.Compose:
    transforms: list[object] = [v2.ToImage()]
    if augment and color_jitter_strength > 0:
        strength = color_jitter_strength
        transforms.append(
            v2.ColorJitter(
                brightness=strength,
                contrast=strength,
                saturation=strength,
                hue=min(0.5, strength / 4.0),
            )
        )
    transforms.extend(
        [
            v2.Resize((img_size, img_size), antialias=True),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=mean, std=std),
        ]
    )
    return v2.Compose(
        transforms
    )


class TileImageDataset(Dataset):
    def __init__(
        self,
        records: list[TileRecord],
        img_size: int,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        augment_config: AugmentationConfig | None = None,
    ) -> None:
        self.records = records
        self.augment_config = augment_config or AugmentationConfig()
        self.transform = make_image_transform(
            img_size,
            mean,
            std,
            augment=self.augment_config.enabled,
            color_jitter_strength=self.augment_config.color_jitter_strength,
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        image = Image.open(record.image_path).convert("RGB")
        image, _ = apply_train_augmentation(image, None, self.augment_config)
        return {
            "image": self.transform(image),
            "file_name": record.file_name,
            "label": torch.tensor(record.label, dtype=torch.long),
        }


class FeatureDataset(Dataset):
    def __init__(self, cache: dict[str, object], split: str, device: torch.device | None = None) -> None:
        self.device = device
        self.features = cache["features"]
        self.class_tokens = cache.get("class_tokens")
        self.labels = torch.as_tensor(cache["labels"], dtype=torch.long)
        self.masks = cache["masks"]
        self.pixel_masks = cache.get("pixel_masks")

        if self.device is not None:
            self.features = self.features.to(self.device)
            if self.class_tokens is not None:
                self.class_tokens = self.class_tokens.to(self.device)
            self.labels = self.labels.to(self.device)
            self.masks = self.masks.to(self.device)
            if self.pixel_masks is not None:
                self.pixel_masks = self.pixel_masks.to(self.device)

        self.file_names = list(cache["file_names"])
        self.splits = list(cache["splits"])
        self.indices = [idx for idx, value in enumerate(self.splits) if value == split]
        if not self.indices:
            raise ValueError(f"No records found for split '{split}'.")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> dict[str, object]:
        idx = self.indices[index]
        item = {
            "features": self.features[idx].float(),
            "label": self.labels[idx],
            "mask": self.masks[idx].bool(),
            "file_name": self.file_names[idx],
        }
        if self.pixel_masks is not None:
            item["pixel_mask"] = self.pixel_masks[idx].bool()
        if self.class_tokens is not None:
            item["class_tokens"] = self.class_tokens[idx].float()
        return item


class TileMILDataset(Dataset):
    def __init__(
        self,
        records: list[TileRecord],
        masks_by_image: dict[int, np.ndarray],
        split: str,
        img_size: int,
        mean: tuple[float, float, float],
        std: tuple[float, float, float],
        grid_size: tuple[int, int],
        augment_config: AugmentationConfig | None = None,
    ) -> None:
        self.records = [record for record in records if record.split == split]
        if not self.records:
            raise ValueError(f"No records found for split '{split}'.")
        self.masks_by_image = masks_by_image
        self.augment_config = augment_config or AugmentationConfig()
        self.transform = make_image_transform(
            img_size,
            mean,
            std,
            augment=self.augment_config.enabled,
            color_jitter_strength=self.augment_config.color_jitter_strength,
        )
        self.grid_size = grid_size
        self.img_size = img_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        image = Image.open(record.image_path).convert("RGB")
        full_mask = self.masks_by_image[record.image_id]
        image, full_mask = apply_train_augmentation(image, full_mask, self.augment_config)
        if full_mask is None:
            raise RuntimeError("TileMILDataset requires a mask array.")
        mask = downsample_mask(full_mask, self.grid_size)
        pixel_mask = resize_mask(full_mask, (self.img_size, self.img_size))
        return {
            "image": self.transform(image),
            "label": torch.tensor(record.label, dtype=torch.long),
            "mask": mask,
            "pixel_mask": pixel_mask,
            "file_name": record.file_name,
        }


def load_coco_annotations(annotation_path: Path) -> dict[str, object]:
    with annotation_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_image_root(data_root: Path) -> Path:
    candidates = [
        data_root / "extracted" / "images" / "default",
        data_root / "images" / "default",
        data_root / "images",
        data_root,
    ]
    for candidate in candidates:
        if candidate.exists() and any(candidate.rglob("*.tif")):
            return candidate
    raise FileNotFoundError(f"Could not find image files under {data_root}.")


def find_annotation_path(data_root: Path) -> Path:
    candidates = [
        data_root / "extracted" / "annotations" / "instances_default.json",
        data_root / "annotations" / "instances_default.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    matches = sorted(data_root.rglob("instances_default.json"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not find instances_default.json under {data_root}.")


def _split_dirs(data_root: Path) -> dict[str, set[str]]:
    split_aliases = {
        "train": ("train", "training"),
        "val": ("val", "valid", "validation"),
        "test": ("test", "testing"),
    }
    search_roots = [data_root, data_root / "extracted"]
    found: dict[str, set[str]] = {}
    for split, aliases in split_aliases.items():
        names: set[str] = set()
        for root in search_roots:
            if not root.exists():
                continue
            for alias in aliases:
                for directory in root.rglob(alias):
                    if not directory.is_dir():
                        continue
                    names.update(
                        path.name
                        for path in directory.rglob("*")
                        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
                    )
        if names:
            found[split] = names
    if {"train", "val", "test"}.issubset(found):
        return found
    return {}


def _stratified_fallback_split(
    labels_by_name: dict[str, int],
    seed: int,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> dict[str, set[str]]:
    rng = random.Random(seed)
    splits = {"train": set(), "val": set(), "test": set()}
    for label in sorted(set(labels_by_name.values())):
        names = sorted(name for name, value in labels_by_name.items() if value == label)
        rng.shuffle(names)
        n_total = len(names)
        n_train = int(round(n_total * ratios[0]))
        n_val = int(round(n_total * ratios[1]))
        train_names = names[:n_train]
        val_names = names[n_train : n_train + n_val]
        test_names = names[n_train + n_val :]
        splits["train"].update(train_names)
        splits["val"].update(val_names)
        splits["test"].update(test_names)
    return splits


def _rectangles_overlap(left: tuple[int, int, int, int], right: tuple[int, int, int, int]) -> bool:
    left_x, left_y, left_width, left_height = left
    right_x, right_y, right_width, right_height = right
    return (
        max(left_x, right_x) < min(left_x + left_width, right_x + right_width)
        and max(left_y, right_y) < min(left_y + left_height, right_y + right_height)
    )


def _spatial_overlap_components(images: Sequence[dict[str, object]]) -> list[set[str]] | None:
    """Group tiles transitively when their source-image footprints overlap.

    Returning ``None`` means the filenames do not expose source coordinates, in
    which case callers may use the legacy sample-level fallback.
    """
    rectangles: list[tuple[int, int, int, int]] = []
    names: list[str] = []
    for image in sorted(images, key=lambda item: str(item["file_name"])):
        name = str(image["file_name"])
        match = _TILE_COORDINATE_PATTERN.search(name)
        if match is None:
            return None
        rectangles.append(
            (
                int(match.group("x")),
                int(match.group("y")),
                int(image["width"]),
                int(image["height"]),
            )
        )
        names.append(name)

    parents = list(range(len(names)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[right_root] = left_root

    for left in range(len(rectangles)):
        for right in range(left + 1, len(rectangles)):
            if _rectangles_overlap(rectangles[left], rectangles[right]):
                union(left, right)

    components: dict[int, set[str]] = {}
    for index, name in enumerate(names):
        components.setdefault(find(index), set()).add(name)
    return sorted(components.values(), key=lambda values: min(values))


def _spatial_group_split(
    images: Sequence[dict[str, object]],
    seed: int,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> dict[str, set[str]] | None:
    components = _spatial_overlap_components(images)
    if components is None:
        return None
    if len(components) < 3:
        raise ValueError(
            "Leakage-free train/val/test splitting requires at least three disconnected "
            f"spatial tile groups, but found {len(components)}."
        )

    labels = {str(image["file_name"]): int(image["binary_label"]) for image in images}
    group_counts = [
        (len(component), sum(labels[name] == 0 for name in component), sum(labels[name] == 1 for name in component))
        for component in components
    ]
    totals = tuple(sum(values[index] for values in group_counts) for index in range(3))
    split_names = ("train", "val", "test")

    def score(assignment: tuple[int, ...]) -> float:
        counts = [[0, 0, 0] for _ in split_names]
        for split_index, values in zip(assignment, group_counts, strict=True):
            for index, value in enumerate(values):
                counts[split_index][index] += value
        if any(values[0] == 0 for values in counts):
            return float("inf")
        value = 0.0
        for split_index, ratio in enumerate(ratios):
            for count_index, total in enumerate(totals):
                if total:
                    value += ((counts[split_index][count_index] - total * ratio) / total) ** 2
        # When the data permits it, strongly prefer keeping both classes in every split.
        if totals[1] and totals[2]:
            value += 10.0 * sum(counts[index][1] == 0 or counts[index][2] == 0 for index in range(3))
        return value

    if len(components) <= 12:
        candidates = itertools.product(range(3), repeat=len(components))
    else:
        rng = random.Random(seed)
        candidates = (tuple(rng.randrange(3) for _ in components) for _ in range(100_000))

    best_score = float("inf")
    best_assignments: list[tuple[int, ...]] = []
    for assignment in candidates:
        candidate_score = score(assignment)
        if candidate_score < best_score - 1e-12:
            best_score = candidate_score
            best_assignments = [assignment]
        elif abs(candidate_score - best_score) <= 1e-12:
            best_assignments.append(assignment)
    if not best_assignments:
        raise ValueError("Could not construct a non-empty leakage-free spatial split.")
    assignment = random.Random(seed).choice(best_assignments)
    splits = {name: set() for name in split_names}
    for split_index, component in zip(assignment, components, strict=True):
        splits[split_names[split_index]].update(component)
    return splits


def _resolve_split_source(
    data_root: Path,
    images: Sequence[dict[str, object]],
    seed: int,
) -> tuple[dict[str, set[str]], str]:
    folder_splits = _split_dirs(data_root)
    if folder_splits:
        return folder_splits, "folders"
    spatial_splits = _spatial_group_split(images, seed)
    if spatial_splits is not None:
        return spatial_splits, f"spatial_{SPATIAL_SPLIT_VERSION}_seed{seed}"
    labels_by_name = {str(image["file_name"]): int(image["binary_label"]) for image in images}
    return _stratified_fallback_split(labels_by_name, seed), f"stratified_6_2_2_fallback_seed{seed}"


def build_records(
    data_root: Path,
    split_seed: int = DEFAULT_SPLIT_SEED,
) -> tuple[list[TileRecord], dict[str, object], str]:
    annotation_path = find_annotation_path(data_root)
    image_root = find_image_root(data_root)
    coco = load_coco_annotations(annotation_path)

    images = coco["images"]
    splits, split_source = _resolve_split_source(data_root, images, split_seed)
    image_paths = {path.name: path for path in image_root.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES}

    records: list[TileRecord] = []
    for image in sorted(images, key=lambda item: item["file_name"]):
        file_name = image["file_name"]
        if file_name not in image_paths:
            raise FileNotFoundError(f"Image listed in annotations is missing: {file_name}")
        split = next((name for name, values in splits.items() if file_name in values), None)
        if split is None:
            continue
        records.append(
            TileRecord(
                image_id=int(image["id"]),
                file_name=file_name,
                image_path=image_paths[file_name],
                label=int(image["binary_label"]),
                width=int(image["width"]),
                height=int(image["height"]),
                split=split,
            )
        )
    return records, coco, split_source


def _decode_uncompressed_rle(rle: dict[str, object]) -> np.ndarray:
    height, width = map(int, rle["size"])
    counts = rle["counts"]
    if not isinstance(counts, list):
        raise ValueError("Compressed COCO RLE strings require pycocotools; this dataset uses uncompressed RLE.")

    flat = np.zeros(height * width, dtype=np.uint8)
    index = 0
    value = 0
    for count in counts:
        count = int(count)
        if value == 1 and count > 0:
            flat[index : index + count] = 1
        index += count
        value = 1 - value
    return flat.reshape((width, height)).T


def _polygon_to_mask(segmentation: Iterable[Iterable[float]], height: int, width: int) -> np.ndarray:
    image = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(image)
    for polygon in segmentation:
        coords = list(polygon)
        if len(coords) >= 6:
            draw.polygon([(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)], outline=1, fill=1)
    return np.asarray(image, dtype=np.uint8)


def build_mask_by_image(coco: dict[str, object]) -> dict[int, np.ndarray]:
    sizes = {int(image["id"]): (int(image["height"]), int(image["width"])) for image in coco["images"]}
    masks = {image_id: np.zeros(size, dtype=np.uint8) for image_id, size in sizes.items()}
    for annotation in coco["annotations"]:
        image_id = int(annotation["image_id"])
        segmentation = annotation["segmentation"]
        if isinstance(segmentation, dict):
            mask = _decode_uncompressed_rle(segmentation)
        elif isinstance(segmentation, list):
            height, width = sizes[image_id]
            mask = _polygon_to_mask(segmentation, height, width)
        else:
            raise TypeError(f"Unsupported segmentation type: {type(segmentation)!r}")
        masks[image_id] |= mask.astype(np.uint8)
    return masks


def downsample_mask(mask: np.ndarray, grid_size: tuple[int, int]) -> torch.Tensor:
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    pooled = F.adaptive_max_pool2d(tensor, grid_size)
    return pooled[0, 0].bool()


def resize_mask(mask: np.ndarray, output_size: tuple[int, int]) -> torch.Tensor:
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    resized = F.interpolate(tensor, size=output_size, mode="nearest")
    return resized[0, 0].bool()


def infer_grid_size(num_tokens: int) -> tuple[int, int]:
    side = int(math.sqrt(num_tokens))
    if side * side != num_tokens:
        raise ValueError(f"Expected square token grid, got {num_tokens} tokens.")
    return side, side
