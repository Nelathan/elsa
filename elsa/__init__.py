"""ELSA (E-means Local Spherical Alignment): spherical activation clustering
with UsuiTrack-inspired polar pull integration.

See SPEC.md for the algorithm, checkpointing/accumulation contract, and invariants.
"""

from .bank import ENGINES, REVIVALS, ElsaBank, center_l2, elsa_tap
from .core import Elsa, ElsaLayer, inverse_depth_clusters

__all__ = [
    "ENGINES",
    "REVIVALS",
    "Elsa",
    "ElsaBank",
    "ElsaLayer",
    "center_l2",
    "elsa_tap",
    "inverse_depth_clusters",
]
