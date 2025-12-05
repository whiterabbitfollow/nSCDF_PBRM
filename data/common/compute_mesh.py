# Copyright (c) 2025, ABB Schweiz AG
# All rights reserved.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF
# THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

import numpy as np
import trimesh
import tqdm

from data.common.cspace_graph import compute_connected_graph


def from_limits(lower, upper, grid_size=32):
    zs = np.linspace(lower, upper, grid_size).T
    return np.stack(np.meshgrid(*zs, indexing="ij"), axis=-1)


class ConfMesh:

    def __init__(
            self,
            vertices=None,
            edges=None,
            bps=None,
            collision_free_func=None,
            mesh=None,
            mask=None,
            limits=None,
            suffix="",
            pnts_sc=None,
            grid_size=32,
            pitch=0.04
    ):
        self.vertices = vertices
        self.edges = edges
        self.bps = bps
        self.collision_free_func = collision_free_func
        self.mask = mask
        self.mesh = mesh
        self.limits = limits
        self.THS = from_limits(*limits, grid_size=grid_size) if limits is not None else None
        self.suffix = suffix
        self.pnts = None
        self.pnts_sc = pnts_sc
        self.pitch = pitch

    @classmethod
    def from_dir(cls, p_dump, suffix="", **kwargs):
        names = ["THS", "vertices", "edges", "bps", "mask", "limits"]
        for n in names:
            p_f = p_dump / f"{n}{suffix}.npy"
            if p_f.exists():
                kwargs[n] = np.load(p_f)
        p_f = p_dump / f"mesh{suffix}.obj"
        if p_f.exists():
            kwargs["mesh"] = trimesh.load_mesh(p_f)
        return cls(**kwargs)

    def dump_to_dir(self, p_dump, dump_names=None):
        names = ["vertices", "edges", "bps", "mask", "limits", "mesh"] # "THS"
        dump_names = dump_names if dump_names is not None else names
        for n in dump_names:
            var = getattr(self, n)
            if var is None:
                continue
            if n == "mesh":
                p_f = p_dump / f"{n}{self.suffix}.obj"
                var.export(p_f)
            else:
                np.save(p_dump / f"{n}{self.suffix}.npy", var)

    def run_pipeline(self, p_dump,  verbose=False):
        p_dump.mkdir(exist_ok=True, parents=True)
        if self.mask is None:
            self.mask = self.compute_main_axes_collision_points(verbose=verbose)

        if self.mask.all():
            return

        if self.vertices is None or self.edges is None:
            self.vertices, self.edges, self.bps = self.compute_graph(verbose=verbose)

        if self.mesh is None:
            self.pnts = self.discritize_graph()
            self.mesh = self.compute_mesh_from_pnts()


    def compute_main_axes_collision_points(self, verbose=False):
        ths = self.THS.reshape(-1, 3)
        iter_o = tqdm.tqdm(ths, desc="collision check") if verbose else ths
        return np.r_[[self.collision_free_func(q) for q in iter_o]]

    def compute_graph(self, verbose=False):
        M = self.mask.reshape(self.THS.shape[:-1])
        verts, edges, bps = compute_connected_graph(
            self.THS,
            M,
            self.collision_free_func,
            verbose=verbose,
            return_bps=True,
            tol_nn=1e-2
        )
        return verts, edges, bps

    def discritize_graph(self, tol = 0.001):
        pnts_interp = []
        for i, j in self.edges:
            v_s = self.vertices[i]
            v_e = self.vertices[j]
            d = np.linalg.norm(v_s - v_e)
            N = int(np.ceil(d / tol) + 1)
            betas = np.linspace(0, 1, N).reshape((-1, 1))
            vs = (1 - betas) * v_s + v_e * betas
            pnts_interp.append(vs)
        pnts_interp = np.vstack(pnts_interp)
        return pnts_interp

    def compute_mesh_from_pnts(self):
        # dps_ = np.vstack([dps, bps])
        # n = np.array([1, 0, 0])
        # M = np.eye(3) - 2 * np.outer(n, n)
        # dps__ = (M @ dps_.T).T
        # dps = np.vstack([dps_, dps__])
        if self.pnts_sc is not None:
            pnts = np.vstack([self.pnts_sc, self.pnts])
        else:
            pnts = self.pnts
        mesh : trimesh.Trimesh = trimesh.voxel.ops.points_to_marching_cubes(pnts, pitch=self.pitch)
        return mesh


if __name__ == "__main__":
    pass