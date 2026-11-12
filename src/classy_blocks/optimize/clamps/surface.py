import numpy as np

from classy_blocks.cbtyping import NPPointListType, NPPointType, PointType, VectorType
from classy_blocks.construct.curves.interpolated import LinearInterpolatedCurve
from classy_blocks.construct.surfaces.triangulated import TriangulatedSurface
from classy_blocks.optimize.clamps.clamp import ClampBase
from classy_blocks.optimize.clamps.curve import CurveClamp
from classy_blocks.util import functions as f
from classy_blocks.util.constants import DTYPE


class PlaneClamp(ClampBase):
    """Clamp that restricts point movement
    during optimization to an infinite plane, defined by point and normal.

    Bounds are not supported."""

    def __init__(self, position: PointType, point: PointType, normal: VectorType):
        point = np.array(point, dtype=DTYPE)
        normal = f.unit_vector(normal)

        # choose a vector that is not collinear with normal
        random_dir = f.unit_vector(normal + np.random.random(3))

        u_dir = f.unit_vector(np.cross(random_dir, normal))
        v_dir = f.unit_vector(np.cross(u_dir, normal))

        def position_function(params) -> NPPointType:
            return point + params[0] * u_dir + params[1] * v_dir

        super().__init__(position, position_function)

    @property
    def initial_guess(self):
        return [0, 0]


class ParametricSurfaceClamp(ClampBase):
    """Clamp that restricts point movement
    during optimization to a surface, defined by a function:

    p = f(u, v);

    Function f must take two parameters 'u' and 'v' and return a single point in 3D space."""

    @property
    def initial_guess(self):
        if self.initial_params is None:
            return [0.0, 0.0]

        return self.initial_params


class TriangulatedSurfaceClamp(CurveClamp):
    """Clamp that restricts point movement
    during optimization to a triangulated surface.

    There's no global parametrization of a triangulated surface so the point moves
    along a cross-section of the surface through its current position; cutting planes
    contain the surface normal and alternate between two orthogonal directions
    on each optimization of this clamp."""

    def __init__(self, position: PointType, surface: TriangulatedSurface):
        self.surface = surface
        # the axis least aligned with the normal; the first rebase makes it tangential
        self.cut = np.eye(3)[np.argmin(np.abs(surface.get_normal(position)))]

        self.rebase(position)

    def rebase(self, position: PointType) -> None:
        self.cut = f.unit_vector(np.cross(self.surface.get_normal(position), self.cut))

        super().__init__(position, LinearInterpolatedCurve(self._get_section(np.asarray(position))))

    def _get_section(self, position: NPPointType) -> NPPointListType:
        loop = min(
            self.surface.get_cross_sections(position, self.cut),
            key=lambda section: np.min(np.linalg.norm(section - position, axis=1)),
        )

        if np.allclose(loop[0], loop[-1]):
            # move the seam of a closed loop to the opposite side so the point can move both ways
            nearest = np.argmin(np.linalg.norm(loop - position, axis=1))
            loop = np.roll(loop[:-1], len(loop) // 2 - nearest, axis=0)

        return loop
