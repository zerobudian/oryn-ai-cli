import unittest

from budian.session_kv_ownership import OwnershipIndex


def digest(byte):
    return bytes([byte]) * 32


class OwnershipIndexTests(unittest.TestCase):
    def test_incomplete_observation_never_proves_exclusive_ownership(self):
        index = OwnershipIndex()
        index.begin(digest(1), digest(2))
        index.observe(digest(1), 1, frozenset((b'hash',)))
        index.release(digest(1))
        self.assertFalse(index.exclusively_idle(1, frozenset((b'hash',)), digest(2)))

    def test_complete_generation_requires_idle_sole_owner_and_unchanged_aliases(self):
        index = OwnershipIndex(complete_from_empty_pool=True)
        index.begin(digest(1), digest(2))
        aliases = frozenset((b'primary', b'alias'))
        index.observe(digest(1), 1, aliases)
        self.assertFalse(index.exclusively_idle(1, aliases, digest(2)))
        index.release(digest(1))
        self.assertTrue(index.exclusively_idle(1, aliases, digest(2)))
        self.assertFalse(index.exclusively_idle(1, frozenset((b'primary',)), digest(2)))
        self.assertFalse(index.exclusively_idle(1, aliases, digest(3)))

    def test_shared_or_anonymous_prefix_is_never_exclusive(self):
        for other in (None, digest(3)):
            with self.subTest(other=other):
                index = OwnershipIndex(complete_from_empty_pool=True)
                index.begin(digest(1), digest(2))
                index.begin(digest(4), other)
                index.observe(digest(1), 1, frozenset((b'hash',)))
                index.observe(digest(4), 1, frozenset((b'hash',)))
                index.release(digest(1))
                index.release(digest(4), preempted=True)
                self.assertFalse(index.exclusively_idle(1, frozenset((b'hash',)), digest(2)))

    def test_reuse_forgets_old_owners_only_after_release(self):
        index = OwnershipIndex(complete_from_empty_pool=True)
        index.begin(digest(1), digest(2))
        index.observe(digest(1), 1, frozenset((b'old',)))
        index.release(digest(1))
        index.reuse(1)
        index.begin(digest(3), digest(4))
        index.observe(digest(3), 1, frozenset((b'new',)))
        index.release(digest(3))
        self.assertTrue(index.exclusively_idle(1, frozenset((b'new',)), digest(4)))
        self.assertFalse(index.exclusively_idle(1, frozenset((b'old',)), digest(2)))

    def test_unknown_events_or_capacity_overflow_permanently_lose_authority(self):
        index = OwnershipIndex(complete_from_empty_pool=True, max_blocks=1)
        index.begin(digest(1), digest(2))
        index.observe(digest(1), 1, frozenset((b'first',)))
        with self.assertRaises(ValueError):
            index.observe(digest(1), 2, frozenset((b'second',)))
        index.release(digest(1))
        self.assertFalse(index.stats()['complete'])
        self.assertFalse(index.exclusively_idle(1, frozenset((b'first',)), digest(2)))

    def test_reset_drops_observations_and_never_restores_authority(self):
        index = OwnershipIndex(complete_from_empty_pool=True)
        index.begin(digest(1), digest(2))
        index.observe(digest(1), 1, frozenset((b'old',)))
        index.reset()
        self.assertFalse(index.stats()['complete'])
        self.assertEqual(index.stats()['blocks'], 0)
        self.assertEqual(index.stats()['active_requests'], 0)
        index.begin(digest(3), digest(4))
        index.observe(digest(3), 1, frozenset((b'old',)))
        index.release(digest(3))
        self.assertFalse(index.exclusively_idle(1, frozenset((b'old',)), digest(4)))

    def test_active_reuse_and_alias_changes_fail_closed(self):
        for action in ('reuse', 'aliases'):
            with self.subTest(action=action):
                index = OwnershipIndex(complete_from_empty_pool=True)
                index.begin(digest(1), digest(2))
                index.observe(digest(1), 1, frozenset((b'old',)))
                with self.assertRaises(ValueError):
                    if action == 'reuse':
                        index.reuse(1)
                    else:
                        index.observe(digest(1), 1, frozenset((b'new',)))
                self.assertFalse(index.stats()['complete'])

    def test_unmaterialized_blocks_never_prove_ownership(self):
        index = OwnershipIndex(complete_from_empty_pool=True)
        index.begin(digest(1), digest(2))
        index.observe(digest(1), 1, frozenset())
        index.release(digest(1))
        self.assertFalse(index.exclusively_idle(1, frozenset(), digest(2)))

    def test_unknown_or_changed_aliases_lose_authority(self):
        for existing in (False, True):
            with self.subTest(existing=existing):
                index = OwnershipIndex(complete_from_empty_pool=True)
                if existing:
                    index.begin(digest(1), digest(2))
                    index.observe(digest(1), 1, frozenset((b'old',)))
                index.aliases_changed(1, frozenset((b'new',)))
                self.assertFalse(index.stats()['complete'])


if __name__ == '__main__':
    unittest.main()
