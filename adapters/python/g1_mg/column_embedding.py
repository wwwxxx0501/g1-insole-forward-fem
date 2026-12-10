"""Embed free FR3 nodes in level-major columns for the geometric preconditioner."""
import numpy as np
import cupy as cp


class ColumnEmbedding:
    def __init__(self, xyz, fixed, row, col, blocks):
        xy, columns = np.unique(xyz[:, :2], axis=0, return_inverse=True)
        bottom = np.full(len(xy), -np.inf)
        np.maximum.at(bottom, columns[fixed], xyz[fixed, 2])
        if not np.all(np.isfinite(bottom)):
            raise ValueError("every FR3 column must have a fixed base")
        free = ~fixed
        heights = np.unique(xyz[free, 2])
        n = len(xy) * len(heights)
        node = columns[free] + len(xy) * np.searchsorted(heights, xyz[free, 2])
        if len(np.unique(node)) != len(node):
            raise ValueError("duplicate free node in FR3 column")
        self.coords = np.vstack([np.column_stack((xy, np.full(len(xy), z))) for z in heights])
        self.bottom = bottom
        r = np.repeat(node, np.diff(row))
        c = node[col]
        missing = np.setdiff1d(np.arange(n), node)
        key = np.r_[r*n + c, missing*(n+1)]
        perm = np.argsort(key)
        sorted_key = key[perm]
        self.row = np.r_[0, np.cumsum(np.bincount(sorted_key//n, minlength=n))].astype('i')
        self.col = (sorted_key % n).astype('i')
        self.blocks = cp.zeros((len(key), 3, 3), 'f')
        slot = np.argsort(perm)
        self.destination = cp.asarray(slot[:len(col)], dtype='i')
        self.blocks[cp.asarray(slot[len(col):], dtype='i')] = cp.eye(3, dtype='f')
        self.source = blocks
        self.node = cp.asarray(node, dtype='i')
        self.refresh()

    def refresh(self):
        self.blocks[self.destination] = self.source
