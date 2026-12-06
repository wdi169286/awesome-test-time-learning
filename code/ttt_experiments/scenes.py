"""Finite scene tasks with disjoint rule identities and scene instances."""

from itertools import combinations, product

import numpy as np
from PIL import Image, ImageDraw

COLORS = ["red", "blue", "green", "yellow"]
SHAPES = ["circle", "square", "triangle"]
SCENES = list(product(range(4), range(3), range(2), range(2)))


def rule_bank():
    patterns = []
    for length in (1, 2, 3, 4):
        for indices in combinations(range(4), length):
            for flip in (0, 1):
                pattern = tuple(
                    (sum((value >> index) & 1 for index in indices) + flip) % 2
                    for value in range(16)
                )
                patterns.append(pattern)
    generator = np.random.default_rng(20261128)
    while len(patterns) < 80:
        pattern = np.zeros(16, dtype=int)
        pattern[generator.choice(16, size=8, replace=False)] = 1
        candidate = tuple(int(value) for value in pattern)
        if candidate not in patterns:
            patterns.append(candidate)
    return patterns


RULES = rule_bank()
DEVELOPMENT_RULES = RULES[:16]
EVALUATION_RULES = RULES[16:]


def label(scene, rule):
    attributes = [scene[0] in (0, 1), scene[1] == 0, scene[2] == 0, scene[3] == 0]
    index = sum(int(value) << bit for bit, value in enumerate(attributes))
    return rule[index]


def text(scene):
    color, shape, position, size = scene
    return f"A {'small' if size == 0 else 'large'} {COLORS[color]} {SHAPES[shape]} is on the {'left' if position == 0 else 'right'} side of the image."


def render(scene):
    color, shape, position, size = scene
    image = Image.new("RGB", (224, 224), "white")
    draw = ImageDraw.Draw(image)
    center = (64 if position == 0 else 160, 112)
    radius = 20 if size == 0 else 36
    box = (
        center[0] - radius,
        center[1] - radius,
        center[0] + radius,
        center[1] + radius,
    )
    if shape == 0:
        draw.ellipse(box, fill=COLORS[color])
    elif shape == 1:
        draw.rectangle(box, fill=COLORS[color])
    else:
        draw.polygon(
            [
                (center[0], center[1] - radius),
                (center[0] - radius, center[1] + radius),
                (center[0] + radius, center[1] + radius),
            ],
            fill=COLORS[color],
        )
    return image


def episode(rule_index, draw, shots, queries, split, query_sampling="per_draw"):
    rules = DEVELOPMENT_RULES if split == "development" else EVALUATION_RULES
    rule = rules[rule_index]
    generator = np.random.default_rng(3000000 + 100 * rule_index + draw)
    labels = np.array([label(scene, rule) for scene in SCENES])
    if query_sampling == "fixed_balanced":
        if queries % 2:
            raise ValueError("Balanced query count must be even")
        query_generator = np.random.default_rng(3100000 + rule_index)
        query_ids = np.concatenate(
            [
                query_generator.permutation(np.flatnonzero(labels == answer))[
                    : queries // 2
                ]
                for answer in (0, 1)
            ]
        ).tolist()
        pool = np.setdiff1d(np.arange(len(SCENES)), query_ids)
        groups = [
            generator.permutation(pool[labels[pool] == answer]) for answer in (0, 1)
        ]
        if min(len(group) for group in groups) < 8:
            raise ValueError("Insufficient balanced support")
        support_ids = (
            np.column_stack((groups[0][:8], groups[1][:8])).reshape(-1)[:shots].tolist()
        )
        return rule, support_ids, query_ids, labels
    if query_sampling != "per_draw":
        raise ValueError("Unknown query sampling convention")
    groups = [
        generator.permutation(np.flatnonzero(labels == answer)) for answer in (0, 1)
    ]
    balanced_size = min(len(group) for group in groups)
    balanced_order = np.column_stack(
        (groups[0][:balanced_size], groups[1][:balanced_size])
    ).reshape(-1)
    # Reserve the maximum nested support before selecting any queries.
    support_pool = balanced_order[:16]
    remaining = generator.permutation(
        np.setdiff1d(np.arange(len(SCENES)), support_pool)
    )
    support_ids = support_pool[:shots].tolist()
    query_ids = remaining[:queries].tolist()
    if set(support_ids) & set(query_ids):
        raise AssertionError("Support/query overlap")
    return rule, support_ids, query_ids, labels
