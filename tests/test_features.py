import numpy as np

from sparse_dictionary_gmm.features import encode, energy_shares, locality, relative_shapes


def test_sparse_code_recovers_the_activities_of_a_day():
    hours = np.arange(48)
    atoms = np.stack([np.exp(-0.5 * ((hours - c) / 2.0) ** 2) for c in (14, 24, 38)])  # morning, noon, evening
    atoms /= np.linalg.norm(atoms, axis=1, keepdims=True)
    day = 3.0 * atoms[0] + 5.0 * atoms[2]  # two activities, the noon atom unused
    r, total = relative_shapes(day[None, :])

    codes = encode(r, atoms, alpha=0.01, n_jobs=1)

    assert np.isclose(r.mean(), 1.0) and np.isclose(total[0], day.sum())
    assert codes[0, 1] < 0.05 * codes[0].max()  # the unused noon atom stays (near) off
    shares = energy_shares(codes, atoms)[0]
    assert shares[2] > shares[0] > 0 and shares.sum() <= 1.0


def test_locality_separates_a_bump_from_a_flat_component():
    bump = np.zeros(48)
    bump[46:] = 1.0
    bump[:2] = 1.0  # wraps around midnight: still one 3-hour window
    flat = np.ones(48)
    assert np.isclose(locality(np.stack([bump]))[0], 1.0)
    assert np.isclose(locality(np.stack([flat]))[0], 6 / 48)
