"""A bounded-integer ordered set with double-logarithmic operations.

This module implements a Van Emde Boas tree over the universe of integers
``[0, 2**k)`` for some integer ``k >= 0``.  The tree stores membership only;
it does not store associated values.  The key invariant is that every node
ows a contiguous universe ``[0, 2**k)`` shifted by its own ``offset``.

Why a recursive layout rather than a flat bitset?  A flat bitset gives O(1)
membership but O(U) predecessor/successor in the worst case.  The recursive
split gives O(log log U) for all operations, which is the point of the
structure.  The cost is a larger constant factor and a recursive shape that
must be rebuilt on every insert that creates a new cluster.
"""

from __future__ import annotations

from typing import List, Optional


class VanEmdeBoasTree:
    """An ordered set of integers drawn from ``[0, 2**bits)``.

    The universe size is ``2**bits``.  ``bits`` must be a non-negative
    integer.  ``bits == 0`` yields a tree whose only possible key is ``0``;
    that case is handled explicitly rather than by a degenerate recursion,
    because a zero-bit universe has no meaningful ``low``/``high`` split.

    The tree is mutable.  ``insert``, ``discard`` and ``clear`` change it;
    ``contains``, ``minimum``, ``maximum``, ``predecessor`` and ``successor``
    observe it.  Iteration yields keys in ascending order.
    """

    __slots__ = (
        "_bits",
        "_universe",
        "_min",
        "_max",
        "_summary",
        "_clusters",
        "_size",
    )

    def __init__(self, bits: int) -> None:
        if not isinstance(bits, int) or isinstance(bits, bool):
            raise TypeError("bits must be an int")
        if bits < 0:
            raise ValueError("bits must be non-negative")
        self._bits = bits
        self._universe = 1 << bits
        self._min: Optional[int] = None
        self._max: Optional[int] = None
        self._summary: Optional[VanEmdeBoasTree] = None
        self._clusters: List[Optional[VanEmdeBoasTree]] = []
        self._size = 0

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    @property
    def bits(self) -> int:
        """Number of bits in the universe; the universe size is ``2**bits``."""
        return self._bits

    @property
    def universe_size(self) -> int:
        """The exclusive upper bound on keys, i.e. ``2**bits``."""
        return self._universe

    def __len__(self) -> int:
        return self._size

    def __bool__(self) -> bool:
        return self._size != 0

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, int) or isinstance(key, bool):
            return False
        return self.contains(key)

    def __iter__(self):
        """Yield keys in ascending order.

        Iterating with ``while``/``successor`` is O(n log log U); a plain
        recursive walk would also be O(n log log U) but with a smaller
        constant.  The successor loop is chosen because it reuses the same
        code path that callers use interactively, so a bug in successor
        shows up in iteration too.
        """
        current = self.minimum()
        while current is not None:
            yield current
            current = self.successor(current)

    def __repr__(self) -> str:
        return f"VanEmdeBoasTree(bits={self._bits}, size={self._size})"

    # ------------------------------------------------------------------
    # Membership
    # ------------------------------------------------------------------

    def contains(self, key: int) -> bool:
        """Return ``True`` iff ``key`` is in the set.

        Keys outside ``[0, 2**bits)`` are rejected with ``False`` rather than
        raising, because the natural reading of ``x in tree`` is a predicate.
        """
        if not isinstance(key, int) or isinstance(key, bool):
            raise TypeError("key must be an int")
        if key < 0 or key >= self._universe:
            return False
        return self._contains(key)

    def _contains(self, key: int) -> bool:
        if self._min is None:
            return False
        if key == self._min or key == self._max:
            return True
        if self._bits == 1:
            # Universe {0, 1}: the only two keys are min and max, already checked.
            return False
        low, high = self._split(key)
        if not self._clusters:
            # Only the min/max element exists; no cluster was ever allocated.
            return False
        cluster = self._clusters[high]
        if cluster is None:
            return False
        return cluster._contains(low)

    # ------------------------------------------------------------------
    # Insertion and removal
    # ------------------------------------------------------------------

    def insert(self, key: int) -> None:
        """Add ``key`` to the set.  Idempotent.

        Raises ``ValueError`` for keys outside the universe and ``TypeError``
        for non-integers.  The distinction matters: an out-of-universe key is
        a caller bug about the domain, not about the type.
        """
        if not isinstance(key, int) or isinstance(key, bool):
            raise TypeError("key must be an int")
        if key < 0 or key >= self._universe:
            raise ValueError(f"key {key} outside universe [0, {self._universe})")
        if self._min is None:
            self._min = key
            self._max = key
            self._size = 1
            return
        if self._contains(key):
            return
        # The recursive insert below assumes the key is not the current min;
        # we handle the min case here by swapping, which is the classic trick
        # that keeps the recursive case simple.
        if key < self._min:
            key, self._min = self._min, key
        if self._bits == 1:
            # Universe {0, 1}: after the swap above, key is 1 and min is 0.
            self._max = key
            self._size += 1
            return
        low, high = self._split(key)
        self._ensure_clusters()
        if self._clusters[high] is None:
            self._clusters[high] = VanEmdeBoasTree(self._bits >> 1)
            if self._summary is None:
                self._summary = VanEmdeBoasTree(self._bits - (self._bits >> 1))
            self._summary.insert(high)
        self._clusters[high].insert(low)
        if key > self._max:
            self._max = key
        self._size += 1

    def discard(self, key: int) -> None:
        """Remove ``key`` if present.  Missing keys are ignored.

        Out-of-universe keys are also ignored rather than raising, matching
        the ``set.discard`` convention.
        """
        if not isinstance(key, int) or isinstance(key, bool):
            raise TypeError("key must be an int")
        if key < 0 or key >= self._universe:
            return
        self._discard(key)

    def remove(self, key: int) -> None:
        """Remove ``key``; raise ``KeyError`` if it is absent."""
        if not isinstance(key, int) or isinstance(key, bool):
            raise TypeError("key must be an int")
        if key < 0 or key >= self._universe or not self._contains(key):
            raise KeyError(key)
        self._discard(key)

    def _discard(self, key: int) -> None:
        if self._min is None:
            return
        if self._min == self._max:
            # Single element; removing it empties the node.
            if key == self._min:
                self._min = None
                self._max = None
                self._size = 0
            return
        if self._bits == 1:
            # Two possible keys, both are min or max.
            if key == 0:
                self._min = 1
            else:
                self._max = 0
            self._size -= 1
            return
        if key == self._min:
            # Promote the successor of min to be the new min.  The successor
            # is found through the summary, which is exactly why the summary
            # exists.
            first_cluster = self._summary.minimum()
            assert first_cluster is not None
            key = (first_cluster << (self._bits >> 1)) | self._clusters[first_cluster].minimum()
            self._min = key
        low, high = self._split(key)
        cluster = self._clusters[high]
        assert cluster is not None
        cluster._discard(low)
        self._size -= 1
        if cluster._min is None:
            self._clusters[high] = None
            assert self._summary is not None
            self._summary._discard(high)
            if key == self._max:
                summary_max = self._summary.maximum()
                if summary_max is None:
                    self._max = self._min
                else:
                    self._max = (summary_max << (self._bits >> 1)) | self._clusters[summary_max].maximum()
        elif key == self._max:
            self._max = (high << (self._bits >> 1)) | cluster.maximum()

    def clear(self) -> None:
        """Remove every key, leaving an empty tree of the same universe size."""
        self._min = None
        self._max = None
        self._summary = None
        self._clusters = []
        self._size = 0

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def minimum(self) -> Optional[int]:
        """Smallest key, or ``None`` if the set is empty."""
        return self._min

    def maximum(self) -> Optional[int]:
        """Largest key, or ``None`` if the set is empty."""
        return self._max

    def predecessor(self, key: int) -> Optional[int]:
        """Largest stored key strictly less than ``key``, or ``None``.

        Out-of-universe keys are clamped into the universe before searching:
        a predecessor query for ``-1`` is the same as for ``0``, and a query
        for ``2**bits`` is the same as for ``2**bits - 1``.  This is the
        useful behaviour for range scans that step past the boundary.
        """
        if not isinstance(key, int) or isinstance(key, bool):
            raise TypeError("key must be an int")
        return self._predecessor(key)

    def _predecessor(self, key: int) -> Optional[int]:
        if self._min is None:
            return None
        if key > self._universe - 1:
            return self._max
        if key <= self._min:
            return None
        if self._bits == 1:
            # Universe {0, 1}; the only key below a stored key is 0.
            return 0 if self._min == 0 else None
        low, high = self._split(key)
        if not self._clusters:
            # Only the min/max element exists, and key > min, so min is the
            # predecessor.
            return self._min
        cluster = self._clusters[high]
        if cluster is not None and cluster._min is not None and low > cluster._min:
            offset = cluster._predecessor(low)
            if offset is not None:
                return (high << (self._bits >> 1)) | offset
        # Either the local cluster has nothing below low, or it is empty.
        # Fall back to the summary to find the previous non-empty cluster.
        assert self._summary is not None
        prev_cluster = self._summary._predecessor(high)
        if prev_cluster is None:
            return self._min
        return (prev_cluster << (self._bits >> 1)) | self._clusters[prev_cluster]._max  # type: ignore[union-attr]

    def successor(self, key: int) -> Optional[int]:
        """Smallest stored key strictly greater than ``key``, or ``None``.

        Out-of-universe keys are clamped as for ``predecessor``.
        """
        if not isinstance(key, int) or isinstance(key, bool):
            raise TypeError("key must be an int")
        return self._successor(key)

    def _successor(self, key: int) -> Optional[int]:
        if self._min is None:
            return None
        if key < self._min:
            return self._min
        if key >= self._max:
            return None
        if self._bits == 1:
            return 1 if self._max == 1 else None
        low, high = self._split(key)
        if not self._clusters:
            # Only the min/max element exists, and key < max, so there is no
            # strictly greater key.
            return None
        cluster = self._clusters[high]
        if cluster is not None and cluster._max is not None and low < cluster._max:
            offset = cluster._successor(low)
            if offset is not None:
                return (high << (self._bits >> 1)) | offset
        assert self._summary is not None
        next_cluster = self._summary._successor(high)
        if next_cluster is None:
            return None
        return (next_cluster << (self._bits >> 1)) | self._clusters[next_cluster]._min  # type: ignore[union-attr]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _ensure_clusters(self) -> None:
        """Allocate the cluster list lazily, sized to the high half.

        The high half of a ``bits``-bit key has ``bits - (bits >> 1)`` bits,
        so there are ``1 << (bits - (bits >> 1))`` possible clusters.  The
        list is created empty by ``__init__`` and by ``clear``; it is filled
        in on the first recursive operation.
        """
        if not self._clusters:
            high_bits = self._bits - (self._bits >> 1)
            self._clusters = [None] * (1 << high_bits)

    def _split(self, key: int):
        """Split ``key`` into ``(low, high)`` for the current universe.

        The low half holds ``bits // 2`` bits and the high half holds the
        rest.  Using floor division for the low half and the remainder for
        the high half keeps the two halves within one bit of each other,
        which is what bounds the recursion depth at ``log log U``.
        """
        low_bits = self._bits >> 1
        low = key & ((1 << low_bits) - 1)
        high = key >> low_bits
        return low, high
