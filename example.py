"""Hand-checkable public metric example. No study data are required."""
import numpy as np
from metrics import ap, auc_risk, binary_h

labels = np.array([0, 1, 0])
scores = np.array([0.2, 0.8, 0.8])
error = np.array([False, True, False])
uncertainty = np.array([0., 1., 1.])
average_precision = ap(labels, scores)
auc, aurc = auc_risk(error, uncertainty)
assert np.isclose(average_precision, 0.5)
assert np.isclose(auc, 0.75)
assert np.isclose(aurc, 5/36)
assert np.allclose(binary_h(np.array([0., .5, 1.])), [0., np.log(2.), 0.])
print(f"AP={average_precision:.3f}, error AUROC={auc:.3f}, expected-tie AURC={aurc:.6f}")

