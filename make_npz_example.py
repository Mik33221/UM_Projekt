from tser.data import make_synthetic
import numpy as np
X,y,groups=make_synthetic(n=600, seed=42)
np.savez_compressed("synthetic_tser.npz",X=X,y=y,groups=groups)
print("Zapisano synthetic_tser.npz",X.shape,y.shape)
