# E6 - Analysis

Segments and equipment: the two segments of E4 differ in equipment but do not separate it. S0 (morning and
evening peaks) has 44% heat pumps, 46% EVs and 68% PV; S1 (late-night load) 58%, 56% and 26%. NMI between the
segments and the eight equipment samples is 0.079.

Detection on the 717 test households (best model per feature set by CV AUC):

| Feature set | Heat pump: test AUC | EV: test AUC |
|---|---|---|
| level (3) | 0.866 | 0.767 |
| level + hand-crafted (13) | 0.939 | 0.837 |
| level + atoms (51) | 0.943 | 0.813 |
| level + curve (51) | 0.940 | 0.781 |
| level + segment (5) | 0.870 | 0.768 |
| level + hand-crafted + atoms (61) | **0.963** | **0.838** |

- H7a supported: atoms add 0.078 [0.056, 0.102] to the heat-pump AUC of the level features.
- H7b supported: atoms add 0.046 [0.018, 0.073] to the EV AUC.

Atoms against the ten hand-crafted load-profiling features: equal for the heat pump (+0.004 [-0.014, +0.022]),
slightly behind for the EV (-0.024 [-0.053, +0.003]). Atoms on top of the hand-crafted features help the heat
pump (+0.023 [0.014, 0.034]) but not the EV (+0.001). The atom fingerprint beats the curve fingerprint for the EV
(curve - atoms = -0.032 [-0.052, -0.012]) and ties for the heat pump. Segment posteriors add nothing to the level
(+0.004 and +0.001): two segments are too coarse to carry the equipment.

Permutation importance of the best models (level + hand-crafted + atoms): heat pump (gradient boosting) relies
on the mean log daily kWh (0.118) and the temperature slope (0.105), then the night atom A01 and morning atoms;
EV (logistic regression) on the day-to-day spread of log kWh (0.205), the mean level (0.119), the temperature
slope (0.087) and the night atom A01 (0.021). An EV makes some days much larger than others; a heat pump makes
use follow the temperature.

The system's detectors use level + hand-crafted + atoms, the best feature set by CV AUC for both targets.
