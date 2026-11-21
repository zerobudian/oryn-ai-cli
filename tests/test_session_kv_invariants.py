import random
import unittest

from budian.session_kv import BlockClaim, SessionKVRegistry

PHASES = {'gpu', 'cpu', 'expired'}


def check_records(registry):
    generation = registry.generation
    for digest, record in registry._records.items():
        assert digest == record.digest
        assert record.phase in PHASES, record.phase
        assert isinstance(record.active_refs, int) and record.active_refs >= 0
        assert isinstance(record.pins, int) and record.pins >= 0
        assert record.generation == generation
        for claim in record.claims.values():
            assert claim.generation == generation
        assert all(isinstance(key, (str, int)) and key != '' for key in record.offload_keys)


def check_plans(registry, plans):
    for plan in plans:
        record = registry._records.get(plan.digest)
        assert record is not None, 'plan for an unknown record'
        assert not record.busy, 'plan for a busy record'
        assert not record.blocked, 'plan for a blocked record'
        assert record.phase != 'expired', 'plan for an expired record'
        assert plan.generation == registry.generation
        if plan.layer == 'gpu':
            assert plan.keys == ()
            claimed = {claim.block_id for claim in record.claims.values()}
            assert set(plan.block_ids) <= claimed
        else:
            assert plan.block_ids == ()
            assert set(plan.keys) <= set(record.offload_keys)


class InvariantTests(unittest.TestCase):
    def test_random_operation_sequences_preserve_every_invariant(self):
        for seed in range(20):
            rng = random.Random(seed)
            clock = [0.0]
            registry = SessionKVRegistry(lambda: clock[0], gpu_seconds=10, host_seconds=30, limit=8)
            pending = []
            for step in range(400):
                clock[0] += rng.choice([0.0, 1.0, 5.0, 20.0])
                digest = f's{rng.randrange(6)}'
                operation = rng.choices(
                    ['begin', 'finish', 'hit', 'touch', 'pin', 'unpin', 'expire', 'complete', 'rotate'],
                    weights=[5, 4, 5, 4, 2, 2, 3, 4, 1])[0]
                with self.subTest(seed=seed, step=step, operation=operation):
                    if operation == 'begin':
                        registry.begin(digest, clock[0])
                    elif operation == 'finish':
                        registry.finish(digest, clock[0])
                    elif operation in ('hit', 'touch'):
                        claims = [BlockClaim(rng.randrange(5), registry.generation)
                                  for _ in range(rng.randrange(3))]
                        keys = tuple(f'k{rng.randrange(5)}' for _ in range(rng.randrange(3)))
                        getattr(registry, operation)(digest, claims, clock[0], keys)
                    elif operation == 'pin':
                        registry.pin(digest)
                    elif operation == 'unpin':
                        registry.unpin(digest, clock[0])
                    elif operation == 'expire':
                        plans = registry.expire(clock[0], pressure=rng.random() < 0.2)
                        check_plans(registry, plans)
                        pending.extend(plans)
                    elif operation == 'complete' and pending:
                        plan = pending.pop(rng.randrange(len(pending)))
                        registry.complete(plan, rng.random() < 0.8, clock[0],
                                          retryable=rng.random() < 0.9)
                    elif operation == 'rotate' and rng.random() < 0.3:
                        registry.rotate(registry.generation + 1)
                        pending.clear()
                    check_records(registry)

    def test_the_same_seed_replays_the_same_plan_order(self):
        def replay(seed):
            rng = random.Random(seed)
            clock = [0.0]
            registry = SessionKVRegistry(lambda: clock[0], gpu_seconds=10, host_seconds=30, limit=8)
            seen = []
            for _ in range(120):
                clock[0] += rng.choice([0.0, 1.0, 5.0, 20.0])
                digest = f's{rng.randrange(4)}'
                registry.begin(digest, clock[0])
                registry.hit(digest, [BlockClaim(rng.randrange(4), registry.generation)],
                             clock[0], (f'k{rng.randrange(4)}',))
                registry.finish(digest, clock[0])
                plans = registry.expire(clock[0], pressure=rng.random() < 0.3)
                seen.append(tuple((plan.digest, plan.layer, plan.reason) for plan in plans))
                for plan in plans:
                    registry.complete(plan, True, clock[0])
            return seen

        for seed in range(5):
            with self.subTest(seed=seed):
                self.assertEqual(replay(seed), replay(seed))

    def test_a_large_registry_stays_bounded_after_sweeps(self):
        clock = [0.0]
        registry = SessionKVRegistry(lambda: clock[0], gpu_seconds=10, host_seconds=30, limit=16)
        for index in range(200):
            registry.begin(f's{index}', clock[0])
            registry.hit(f's{index}', [BlockClaim(index, registry.generation)], clock[0], (f'k{index}',))
            registry.finish(f's{index}', clock[0])
        for plan in registry.expire(clock[0] + 11):
            registry.complete(plan, True, clock[0] + 11)
        for plan in registry.expire(clock[0] + 31):
            registry.complete(plan, True, clock[0] + 31)
        self.assertEqual(registry.expire(clock[0] + 32), [])
        self.assertEqual(registry.stats()['records'], 0)
        self.assertEqual(registry.expire(clock[0] + 33), [])
