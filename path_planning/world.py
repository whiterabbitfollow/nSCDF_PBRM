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


import pathlib

import trimesh
import numpy as np


from data.demo.cfg import LIMS
from data.demo.system import get_man, make_sphere_obst
from learn.demo.load_exp_models import load_model_from_exp_name
from path_planning.misc import compute_cspace_mesh, sdf_compute, extract_nn_weights


class CollisionChecker:

    def __init__(self, dims, Ws, bs, Ws_sc=None, bs_sc=None):
        self.dims = dims
        self.Ws = Ws
        self.bs = bs
        self.include_sc = Ws_sc is not None
        self.Ws_sc = Ws_sc
        self.bs_sc = bs_sc

    def sdf(self, q):
        m, k = self.dims.shape
        c = q.size
        X = np.full((k + c, m), 0.0)
        for i in range(m):
            X[:k, i] = self.dims[i]
            X[k:, i] = q
        sd = sdf_compute(X, *self.Ws, *self.bs).min()
        if self.include_sc:
            sd_sc, = sdf_compute(q[:, None], *self.Ws_sc, *self.bs_sc).ravel()
            sd = min(sd, sd_sc)
        return sd

    def collision_free_transition(self, v_s, v_e, radius_tol=0.0, dist_tol=1e-2):
        i = 0
        # r_s = self.sdf(x_s)
        # r_e = self.sdf(x_e)
        # v_s = np.full((x_s.size + 1), 0, dtype=np.float64)
        # v_s[:-1] = x_s
        # v_s[-1] = r_s
        # v_e = np.full((x_e.size + 1), 0, dtype=np.float64)
        # v_e[:-1] = x_e
        # v_e[-1] = r_e
        points = [v_s, v_e]
        if v_s[-1] < radius_tol or v_s[-1] < radius_tol:
            return False, points
        while i < len(points) - 1:
            v_l = points[i]
            x_l, r_l = v_l[:-1], v_l[-1]
            v_r = points[i + 1]
            x_r, r_r = v_r[:-1], v_r[-1]
            direction = x_r - x_l
            dist = np.linalg.norm(direction)
            if dist < (r_l + r_r) or (dist < dist_tol):
                # connected
                i += 1
                continue
            direction_n = direction / dist
            x_l_ = direction_n * r_l + x_l
            x_r_ = -direction_n * r_r + x_r
            x_m = (x_l_ + x_r_) / 2
            r_m = self.sdf(x_m)
            # (x_l, r_l) --- (x_m, r_m) --- (x_r, r_r)
            if r_m <= radius_tol:
                return False, points
            # TODO: maybe too computationally heavy...
            v_m = np.full((x_l.size + 1), 0, dtype=np.float64)
            v_m[:-1] = x_m
            v_m[-1] = r_m
            points = points[:i + 1] + [v_m] + points[i + 1:]
            dist_s_l = np.linalg.norm(x_l - x_m)  # TODO: have I not already computed this?
            connected_l = (dist_s_l - r_l - r_m) < 0
            if not connected_l:
                continue
            i += 1
            dist_s_r = np.linalg.norm(x_m - x_r)
            connected_r = (dist_s_r - r_r - r_m) < 0
            if not connected_r:
                continue
            i += 1
        return True, points


class World:

    def __init__(
            self,
            man,
            model,
            dims,
            obstacles,
            config_dim=3,
            lims=None,
            p_pers=None,
            model_sc=None,
            cc=None
    ):
        self.p_pers = p_pers if p_pers is not None else pathlib.Path(__file__).parent
        self.man = man
        self.model = model
        self.model_sc = model_sc
        self.config_dim = config_dim
        if lims is None:
            self.lims = np.c_[np.ones(config_dim, ) * -1, np.ones(config_dim, )].T
        else:
            self.lims = lims
        self.dims = dims
        self.obstacles = obstacles
        self.include_sc = self.model_sc is not None
        self.cm = trimesh.collision.CollisionManager()
        for i, o in enumerate(self.obstacles):
            self.cm.add_object(name=f"obst_{i}", mesh=o)
            # o.visual.face_colors = [255, 0, 0]
        if cc is not None:
            self.cc = cc
        else:
            Ws, Bs = extract_nn_weights(model)
            Ws_sc, Bs_sc = None, None
            if self.include_sc:
                Ws_sc, Bs_sc = extract_nn_weights(model_sc)
            self.cc = CollisionChecker(self.dims, Ws, Bs, Ws_sc, Bs_sc)

    @classmethod
    def make_demo_world(cls, seed=0):
        model = load_model_from_exp_name("pretrained")
        man = get_man()
        all_dims, all_obst = [], []
        for i in range(10):
            dims, obst = make_sphere_obst(seed=(seed + 1) * 10_000 + i)
            all_dims.append(dims)
            all_obst.append(obst)
        all_dims = np.vstack(all_dims)
        return cls(
            man,
            model,
            dims=all_dims,
            obstacles=all_obst,
            lims=LIMS
        )

    def get_cspace_mesh(self, nr_grid_points=100, pitch=0.1, pad_confs=None, f_name=f"world_cspace.obj", clear=False):
        p_pers = self.p_pers
        p_cpace = p_pers / f_name
        if not p_cpace.exists() or clear:
            G = nr_grid_points
            mesh = compute_cspace_mesh(
                self.sdf,
                pitch=pitch,
                batch_size=G ** 2,
                nr_points=G,
                verbose=True,
                grid_l_u=self.lims[:, :3],
                pad_confs=pad_confs
            )
            mesh.export(p_cpace)
        else:
            mesh = trimesh.load_mesh(p_cpace)
        return mesh

    def sample_coll(self, limits=None, with_radius=False, size=1):
        xs_f = np.empty((0, self.config_dim))
        while xs_f.shape[0] < size:
            remaining = size - xs_f.shape[0]
            xs_batch = self.sample(limits=limits, nr_samples=remaining)
            m = self.coll_free(xs_batch)
            xs_batch_f = xs_batch[~m]
            xs_f = np.append(xs_f, xs_batch_f, axis=0)
        xs_f = xs_f[:size]
        if size == 1:
            xs_f = xs_f.ravel()
        if with_radius:
            return np.c_[xs_f, self.sdf(xs_f)]
        else:
            return xs_f

    def sample_coll_free(self, limits=None, with_radius=False, size=1):
        xs_f = np.empty((0, self.config_dim))
        while xs_f.shape[0] < size:
            remaining = size - xs_f.shape[0]
            xs_batch = self.sample(limits=limits, nr_samples=remaining)
            if len(xs_batch.shape) == 1:
                xs_batch = xs_batch.reshape(1, -1)
            m = self.coll_free(xs_batch)
            xs_batch_f = xs_batch[m]
            xs_f = np.append(xs_f, xs_batch_f, axis=0)
        xs_f = xs_f[:size]
        if with_radius:
            xs_f = np.c_[xs_f, self.sdf(xs_f)]
        if size == 1:
            return xs_f.ravel()
        else:
            return xs_f

    def get_smallest_distance(self, q):
        return self.man.smallest_distance(q, cm_obst=self.cm)

    def sample_non_trivial_query(self, margin=0.0):
        while True:
            q_s, q_g = self.sample(nr_samples=2)
            if any(self.sdf(q) < margin for q in (q_s, q_g)):
                continue
            v_s = np.r_[q_s, self.cc.sdf(q_s)]
            v_g = np.r_[q_g, self.cc.sdf(q_g)]
            status, _ = self.cc.collision_free_transition(v_s, v_g)
            if status:
                continue
            break
        return q_s, q_g

    def sample_coll_free_gt(self, limits=None, size=1):
        xs_f = np.empty((0, self.config_dim))
        while xs_f.shape[0] < size:
            remaining = size - xs_f.shape[0]
            xs_batch = self.sample(limits=limits, nr_samples=remaining)
            if len(xs_batch.shape) == 1:
                xs_batch = xs_batch.reshape(1, -1)
            m = [self.is_collision_free_gt(x) for x in xs_batch]
            xs_batch_f = xs_batch[m]
            xs_f = np.append(xs_f, xs_batch_f, axis=0)
        xs_f = xs_f[:size]
        if size == 1:
            return xs_f.ravel()
        else:
            return xs_f

    def sample(self, limits=None, nr_samples=1):
        limits = limits if limits is not None else self.lims
        if nr_samples == 1:
            size = (self.config_dim,)
        else:
            size = (nr_samples, self.config_dim)
        samples = np.random.uniform(limits[0], limits[1], size=size)
        if nr_samples == 1:
            samples = samples.ravel()
        return samples

    def is_collision_free_gt(self, q, return_extra=False):
        if self.include_sc:
            is_free = (
                    self.man.is_collision_free(q, cm_obst=self.cm, return_extra=return_extra)
                    and
                    self.man.is_collision_free_self(q)
            )
        else:
            is_free = self.man.is_collision_free(q, cm_obst=self.cm, return_extra=return_extra)
        return is_free

    def coll_free(self, x):
        sd = self.sdf(x)
        return sd > 0

    def sdf(self, x, reduce=True):
        sd = self.model.sdf(x, dims=self.dims, reduce=reduce)
        if self.include_sc:
            sd_sc = self.model_sc.sdf(x)
            if reduce:
                sd = np.minimum(sd, sd_sc)
            else:
                sd = np.r_[sd, sd_sc]
        return sd

    def grad(self, x, reduce=True):
        if self.include_sc:
            grads_obs, sd = self.model.compute_grad(x, dims=self.dims, reduce=reduce, return_dists=True)
            grads_sc, sd_sc = self.model_sc.compute_grad(x, return_dists=True)
            if reduce:
                grads_all = np.stack([grads_obs, grads_sc])
                sd_all = np.stack([sd, sd_sc])
                indxs = sd_all.argmin(axis=0)
                grads = grads_all[indxs]
            else:
                grads = np.vstack([grads_obs, grads_sc])
            if reduce and len(x.shape) == 1:
                grads = grads.ravel()
        else:
            grads = self.model.compute_grad(x, dims=self.dims, reduce=reduce)
        return grads

    def render(self, scene, border=True):
        if self.config_dim == 2:
            pass
            # scene : plt.Axes
            # for p, r in zip(self.poses_obs, self.radiis_obs):
            #     scene.add_patch(Circle(p, r, alpha=1))
            # if border:
            #     scene.add_patch(Rectangle((-1, -1), 2, 2, edgecolor="black", facecolor="none"))
        elif self.config_dim >= 3:
            scene: trimesh.Scene
            # sph = trimesh.creation.icosphere(radius=r)
            # sph.visual.face_colors = [0, 0, 255]
            # sph.apply_translation(c)
            scene.add_geometry(self.obstacles)
            scene.add_geometry(trimesh.creation.axis())
            # if border:
            #     box = trimesh.creation.box((2, 2, 2))
            #     box.visual.face_colors = [0, 0, 255, 100]
            #     scene.add_geometry(box)


if __name__ == "__main__":
    pass
