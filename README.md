# simple_van_emde_boas_tree

A bounded-integer ordered set with `O(log log U)` membership, insert, delete,
predecessor and successor, where `U = 2**bits` is the universe size.

```python
from simple_van_emde_boas_tree import VanEmdeBoasTree

tree = VanEmdeBoasTree(8)          # keys are integers in [0, 256)
tree.insert(3)
tree.insert(200)
tree.insert(17)

tree.contains(17)                  # True
tree.minimum()                     # 3
tree.maximum()                     # 200
tree.predecessor(17)               # 3
tree.successor(17)                 # 200
list(tree)                         # [3, 17, 200]

tree.discard(3)
tree.minimum()                     # 17
```

## Why this exists

The usual Python answer for an ordered set of integers is a sorted list, a
`bisect`-maintained array, or a balanced tree.  All three give `O(log n)`
operations.  A Van Emde Boas tree gives `O(log log U)`, which for a universe
of, say, `2**32` is five levels instead of thirty-two.  The trade-off is
that the universe must be fixed and bounded up front, and the constant factor
is larger: each node owns a summary tree and a list of clusters, so a tree
over `2**16` keys uses thousands of small objects.  This library is worth
reaching for when the universe is known and small enough that `log log U`
matters, and not worth it for an unbounded key space.

## The awkward edge

Keys must lie in `[0, 2**bits)`.  `insert` raises `ValueError` for a key
outside that range, while `contains`, `discard` and `predecessor`/`successor`
clamp or return `False` instead.  The asymmetry is deliberate: inserting a key
that can never be stored is a bug in the caller's domain model, whereas a
membership test on an out-of-range key is a perfectly reasonable predicate.

`bits == 0` is a valid tree whose only possible key is `0`.  It is handled as
a special case rather than by a degenerate recursion, because a zero-bit
universe has no `low`/`high` split.

## API

`VanEmdeBoasTree(bits)` constructs a tree over `[0, 2**bits)`.  `bits` must be
a non-negative `int`; `bool` is rejected.

- `bits` — property, the constructor argument.
- `universe_size` — property, `2**bits`.
- `contains(key) -> bool` — membership; out-of-universe keys return `False`.
- `insert(key) -> None` — add a key; idempotent; `ValueError` if out of range.
- `discard(key) -> None` — remove if present; silent otherwise.
- `remove(key) -> None` — remove; `KeyError` if absent.
- `clear() -> None` — empty the set.
- `minimum() -> int | None`, `maximum() -> int | None`.
- `predecessor(key) -> int | None`, `successor(key) -> int | None` — strict
  inequalities; out-of-universe keys are clamped into the universe first.
- `len(tree)`, `bool(tree)`, `key in tree`, `iter(tree)` in ascending order.

## Performance

The window keeps a bounded buffer, so `push` is constant time and memory does not
grow with the length of the stream. `peak` and `trough` are linear in the window
size, which is the trade that keeps `push` cheap.

