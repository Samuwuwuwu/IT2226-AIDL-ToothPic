"""Photo identity and conservative split groups for the dental dataset."""

import hashlib
from collections import defaultdict


class Components:
    def __init__(self, ids):
        self.parent = {ident: ident for ident in ids}

    def root(self, ident):
        while ident != self.parent[ident]:
            self.parent[ident] = self.parent[self.parent[ident]]
            ident = self.parent[ident]
        return ident

    def join(self, left, right):
        a, b = self.root(left), self.root(right)
        self.parent[max(a, b)] = min(a, b)

    def groups(self):
        groups = defaultdict(list)
        for ident in sorted(self.parent):
            groups[self.root(ident)].append(ident)
        return list(groups.values())


def group_id(prefix, members):
    digest = hashlib.sha256("\n".join(sorted(members)).encode()).hexdigest()
    return prefix + digest[:24]


def photo_graph(ids, exact_edges, pairs, candidate_edges, split_only_edges=()):
    """Keep strong photo identity separate from broader split-only links.

    Existing match evidence supplies all edges. A broad link can keep two
    records in one split without authorizing annotation projection.
    """
    photos, splits = Components(ids), Components(ids)
    for a, b in exact_edges:
        photos.join(a, b)
        splits.join(a, b)
    for pair in pairs:
        a, b = pair["query"], pair["reference"]
        if (pair["correlation"] >= .70 and pair["inliers"] >= 18
                and pair["inlier_fraction"] >= .35
                and min(pair["overlap"]) >= .15 and max(pair["overlap"]) >= .60):
            splits.join(a, b)
        if (pair["correlation"] >= .95 and pair["inliers"] >= 35
                and pair["inlier_fraction"] >= .5):
            photos.join(a, b)
            splits.join(a, b)
    for a, b in candidate_edges:
        # Candidate audit links have already passed its strong-match check.
        photos.join(a, b)
        splits.join(a, b)
    for a, b in split_only_edges:
        splits.join(a, b)
    return photos.groups(), splits.groups()
