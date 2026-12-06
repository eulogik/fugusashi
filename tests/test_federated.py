"""Client-level DP behavior of the federated aggregator."""

from __future__ import annotations

import numpy as np

from fugusashi.federated import FederatedRouter


def test_update_is_clipped_before_noise():
    router = FederatedRouter(noise_multiplier=0.0, clip_norm=1.0, min_clients=1)
    router.global_weights = np.zeros(10)
    local = np.full(10, 100.0)  # norm far above the clip norm
    router.submit_update("c1", local, n_samples=100)
    update = router._pending_updates[0]
    assert np.linalg.norm(update.gradient) <= 1.0 + 1e-6


def test_aggregation_moves_global_weights():
    router = FederatedRouter(noise_multiplier=0.0, clip_norm=1.0, min_clients=1, embed_dim=3)
    router.global_weights = np.zeros(4)
    router.submit_update("c1", np.ones(4), n_samples=10)
    round_info = router.aggregate()
    assert round_info is not None
    assert np.linalg.norm(router.global_weights) > 0


def test_noise_scale_uses_clip_norm():
    rng_state = np.random.get_state()
    np.random.seed(0)
    try:
        router = FederatedRouter(noise_multiplier=6.2, clip_norm=1.0, min_clients=1)
        router.global_weights = np.zeros(2000)
        router.submit_update("c1", np.zeros(2000), n_samples=10)
        update = router._pending_updates[0]
        # Empirical std should be close to sigma * S (6.2), not std(data).
        assert 5.0 < float(np.std(update.gradient)) < 7.5
    finally:
        np.random.set_state(rng_state)
