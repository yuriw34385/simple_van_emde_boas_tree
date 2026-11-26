import unittest

from simple_van_emde_boas_tree import VanEmdeBoasTree


class ConstructorTests(unittest.TestCase):
    def test_zero_bits_has_universe_one(self):
        tree = VanEmdeBoasTree(0)
        self.assertEqual(tree.bits, 0)
        self.assertEqual(tree.universe_size, 1)
        self.assertEqual(len(tree), 0)
        self.assertIsNone(tree.minimum())
        self.assertIsNone(tree.maximum())

    def test_rejects_negative_bits(self):
        with self.assertRaises(ValueError):
            VanEmdeBoasTree(-1)

    def test_rejects_non_int_bits(self):
        with self.assertRaises(TypeError):
            VanEmdeBoasTree(2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            VanEmdeBoasTree(True)  # type: ignore[arg-type]


class ZeroBitTreeTests(unittest.TestCase):
    def test_insert_and_contains_only_zero(self):
        tree = VanEmdeBoasTree(0)
        tree.insert(0)
        self.assertTrue(tree.contains(0))
        self.assertEqual(len(tree), 1)
        self.assertEqual(tree.minimum(), 0)
        self.assertEqual(tree.maximum(), 0)

    def test_insert_out_of_universe_raises(self):
        tree = VanEmdeBoasTree(0)
        with self.assertRaises(ValueError):
            tree.insert(1)

    def test_discard_zero_empties(self):
        tree = VanEmdeBoasTree(0)
        tree.insert(0)
        tree.discard(0)
        self.assertFalse(tree.contains(0))
        self.assertEqual(len(tree), 0)
        self.assertIsNone(tree.minimum())

    def test_remove_missing_raises_key_error(self):
        tree = VanEmdeBoasTree(0)
        with self.assertRaises(KeyError):
            tree.remove(0)


class MembershipTests(unittest.TestCase):
    def test_contains_out_of_universe_is_false(self):
        tree = VanEmdeBoasTree(4)
        tree.insert(3)
        self.assertFalse(tree.contains(-1))
        self.assertFalse(tree.contains(16))
        self.assertTrue(tree.contains(3))

    def test_contains_rejects_non_int(self):
        tree = VanEmdeBoasTree(4)
        with self.assertRaises(TypeError):
            tree.contains("3")  # type: ignore[arg-type]

    def test_dunder_contains_returns_false_for_non_int(self):
        tree = VanEmdeBoasTree(4)
        self.assertNotIn("3", tree)
        self.assertNotIn(True, tree)

    def test_insert_is_idempotent(self):
        tree = VanEmdeBoasTree(4)
        tree.insert(5)
        tree.insert(5)
        self.assertEqual(len(tree), 1)


class OrderingTests(unittest.TestCase):
    def test_min_max_track_inserts(self):
        tree = VanEmdeBoasTree(8)
        for value in (10, 3, 200, 7, 128):
            tree.insert(value)
        self.assertEqual(tree.minimum(), 3)
        self.assertEqual(tree.maximum(), 200)

    def test_iteration_is_ascending(self):
        tree = VanEmdeBoasTree(8)
        values = [17, 4, 200, 1, 128, 4]
        for value in values:
            tree.insert(value)
        self.assertEqual(list(tree), sorted(set(values)))

    def test_predecessor_and_successor_inside(self):
        tree = VanEmdeBoasTree(8)
        for value in (1, 4, 17, 128, 200):
            tree.insert(value)
        self.assertEqual(tree.predecessor(17), 4)
        self.assertEqual(tree.successor(17), 128)
        self.assertIsNone(tree.predecessor(1))
        self.assertIsNone(tree.successor(200))

    def test_predecessor_clamps_out_of_universe(self):
        tree = VanEmdeBoasTree(4)
        tree.insert(2)
        tree.insert(9)
        self.assertEqual(tree.predecessor(-5), None)
        self.assertEqual(tree.predecessor(100), 9)

    def test_successor_clamps_out_of_universe(self):
        tree = VanEmdeBoasTree(4)
        tree.insert(2)
        tree.insert(9)
        self.assertEqual(tree.successor(-5), 2)
        self.assertIsNone(tree.successor(100))

    def test_empty_tree_queries(self):
        tree = VanEmdeBoasTree(4)
        self.assertIsNone(tree.predecessor(5))
        self.assertIsNone(tree.successor(5))
        self.assertEqual(list(tree), [])


class RemovalTests(unittest.TestCase):
    def test_discard_missing_is_silent(self):
        tree = VanEmdeBoasTree(4)
        tree.discard(3)
        self.assertEqual(len(tree), 0)

    def test_discard_out_of_universe_is_silent(self):
        tree = VanEmdeBoasTree(4)
        tree.insert(3)
        tree.discard(-1)
        tree.discard(99)
        self.assertEqual(list(tree), [3])

    def test_remove_present(self):
        tree = VanEmdeBoasTree(4)
        tree.insert(3)
        tree.remove(3)
        self.assertFalse(tree.contains(3))

    def test_remove_missing_raises(self):
        tree = VanEmdeBoasTree(4)
        with self.assertRaises(KeyError):
            tree.remove(3)

    def test_discard_min_promotes_successor(self):
        tree = VanEmdeBoasTree(8)
        for value in (1, 4, 17, 128, 200):
            tree.insert(value)
        tree.discard(1)
        self.assertEqual(tree.minimum(), 4)
        self.assertEqual(list(tree), [4, 17, 128, 200])

    def test_discard_max_promotes_predecessor(self):
        tree = VanEmdeBoasTree(8)
        for value in (1, 4, 17, 128, 200):
            tree.insert(value)
        tree.discard(200)
        self.assertEqual(tree.maximum(), 128)
        self.assertEqual(list(tree), [1, 4, 17, 128])

    def test_discard_all_leaves_empty(self):
        tree = VanEmdeBoasTree(8)
        values = [1, 4, 17, 128, 200]
        for value in values:
            tree.insert(value)
        for value in values:
            tree.discard(value)
        self.assertEqual(len(tree), 0)
        self.assertIsNone(tree.minimum())
        self.assertIsNone(tree.maximum())

    def test_clear(self):
        tree = VanEmdeBoasTree(8)
        for value in (1, 4, 17):
            tree.insert(value)
        tree.clear()
        self.assertEqual(len(tree), 0)
        self.assertFalse(tree)


class BoundaryTests(unittest.TestCase):
    def test_two_bit_universe(self):
        tree = VanEmdeBoasTree(2)
        for value in (0, 1, 2, 3):
            tree.insert(value)
        self.assertEqual(list(tree), [0, 1, 2, 3])
        self.assertEqual(tree.predecessor(2), 1)
        self.assertEqual(tree.successor(1), 2)

    def test_one_bit_universe(self):
        tree = VanEmdeBoasTree(1)
        tree.insert(1)
        self.assertEqual(tree.minimum(), 1)
        self.assertEqual(tree.maximum(), 1)
        self.assertIsNone(tree.predecessor(1))
        self.assertIsNone(tree.successor(1))

    def test_full_small_universe(self):
        tree = VanEmdeBoasTree(4)
        for value in range(16):
            tree.insert(value)
        self.assertEqual(list(tree), list(range(16)))
        self.assertEqual(len(tree), 16)

    def test_reinsert_after_clear(self):
        tree = VanEmdeBoasTree(4)
        tree.insert(7)
        tree.clear()
        tree.insert(7)
        self.assertEqual(list(tree), [7])


if __name__ == "__main__":
    unittest.main()
