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

import traceback

import numpy as np
import trimesh
import point_cloud_utils as pcu

from data.common.compute_mesh import ConfMesh

from data.common.pipeline import run_pipeline
from data.demo.system import get_man, make_sphere_obst
import data.demo.cfg as cfg


class SCDFMakerDOF3:

    def __init__(self, seed, p_seed_root, grid_size=32, verbose=False, pitch=0.04, dims=None, is_val=False):
        self.seed = seed
        self.grid_size = grid_size
        self.p_seed_root = p_seed_root
        self.man = get_man()
        if dims is None:
            self.dims, obst = make_sphere_obst(seed=seed)
        else:
            self.dims = dims
            obst = make_sphere_obst(dims)
        self.cm_obst = trimesh.collision.CollisionManager()
        self.cm_obst.add_object("obst", obst)
        self.verbose = verbose
        self.pitch = pitch
        self.is_val = is_val

    @classmethod
    def from_dims(cls, seed_nr, dims, *args, **kwargs):
        return cls(seed_nr, *args, **kwargs, dims=dims)

    def coll_free_func(self, q):
        return self.man.is_collision_free(q, cm_obst=self.cm_obst)

    def run(self):
        verbose = self.verbose
        p_seed = self.p_seed_root / f"seed_{self.seed}" / "dof_3"
        p_seed.mkdir(exist_ok=True, parents=True)
        limits = cfg.LIMS[:, :3] # scaled limits
        cmesh = ConfMesh(
            limits=limits,
            collision_free_func=self.coll_free_func,
            grid_size=self.grid_size,
            pitch=self.pitch
        )
        try:
            cmesh.run_pipeline(p_seed, verbose=verbose)
            cmesh.dump_to_dir(p_seed)
        except:
            with (p_seed / "error").open("w") as fp:
                fp.write(traceback.format_exc())
            return
        mesh = cmesh.mesh
        if mesh is not None:
            nr_samples = 2048
            qs = np.random.uniform(limits[0], limits[1], size=(nr_samples, 3))
            faces = mesh.faces
            vertices = mesh.vertices
            sdfs_, fid, bc = pcu.signed_distance_to_mesh(qs, vertices, faces, lower_bound=-np.inf)
            v_c = pcu.interpolate_barycentric_coords(faces, fid, bc, vertices)
            sdfs = np.linalg.norm(v_c - qs, axis=1)
            is_inside = np.sign(sdfs_) <= 0
            sdfs[is_inside] *= -1
            data_set = np.c_[qs, sdfs]
            np.save(p_seed.parent / f"data_dof_3.npy", data_set)
            np.save(p_seed.parent / f"dims.npy", self.dims)
        if self.is_val and mesh is not None:
            self.compute_val_distances(cmesh)

    def compute_val_distances(self, cmesh):
        qs = cmesh.THS.reshape(-1, 3)
        mesh = cmesh.mesh
        faces = mesh.faces
        vertices = mesh.vertices
        sdfs_, fid, bc = pcu.signed_distance_to_mesh(qs, vertices, faces, lower_bound=-np.inf)
        v_c = pcu.interpolate_barycentric_coords(faces, fid, bc, vertices)
        sdfs = np.linalg.norm(v_c - qs, axis=1)
        is_inside = np.sign(sdfs_) <= 0
        sdfs[is_inside] *= -1
        data_set = np.c_[qs, sdfs]
        p = self.p_seed_root / f"seed_{self.seed}" / "dof_3" / "data_set_val.npy"
        np.save(p, data_set)


def instance_maker_func(seed, p_seed_root, **kwargs):
    SCDFMakerDOF3(seed, p_seed_root, **kwargs).run()


if __name__ == "__main__":
    run_pipeline(
        cfg,
        instance_maker_func,
        data_name="data_dof_3",
        make_val=False
    )