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


import time
import numpy as np
import tqdm

from pbrm.helpers import (
    get_edges_n_weights,
    steepest_descent_with_lims,
    sphere_sequence_is_connected
)


def compute_roadmap(
        world,
        nr_samples,
        seed=None,
        grow=True,
        verbose=False,
        sample_size=10_000,
        sort_radii=False,
        connection_radius=None,
        radius_tol=.01
):
    time_s = time.time()
    if seed is not None:
        np.random.seed(seed)
    (time_e_dist, time_e_grow), verts, radiis, hyper_planes = generate_samples(
        world,
        nr_samples,
        grow=grow,
        sample_size=sample_size,
        verbose=verbose,
        sort_radii=sort_radii
    )
    time_generate = time.time() - time_s
    time_s_ = time.time()
    D, edges, M = get_edges_n_weights(
        verts, radiis, include_mask=True
    )
    time_initial_edges = time.time() - time_s_
    edges_start = edges.shape[0]
    time_s_ = time.time()
    edges_transitions = None
    edges_transitions = connect_within_hyperplanes(
        world, verts, radiis, M, D, hyper_planes, verbose=verbose, radius_tol=radius_tol
    )
    time_connect_edges = time.time() - time_s_
    if verbose:
        print(f"End, time taken: {time.time() - time_s: 0.2f}")
    stats = {
        "time_generate": time_generate,
        "time_generate_dist": time_e_dist,
        "time_generate_grow": time_e_grow,
        "time_initial_edges": time_initial_edges,
        "time_connect_edges": time_connect_edges,
        "edges_start": edges_start
    }
    return stats, verts, radiis, M, D, edges_transitions


def generate_samples(
        world,
        nr_samples,
        grow=True,
        verbose=False,
        sample_size=10_000,
        sort_radii=False
):
    centers = np.array([]).reshape((0, world.config_dim))
    radiis = np.array([]).reshape((0,))
    if verbose:
        tbar = tqdm.tqdm(total=radiis.size)
    else:
        tbar = None
    time_s = time.time()
    while centers.shape[0] < nr_samples:
        zs = world.sample_coll_free(size=sample_size, with_radius=True)
        xs, rs = zs[:, :-1], zs[:, -1]
        if sort_radii:
            indxs = np.argsort(rs)
            indxs = indxs[::-1]
            xs = xs[indxs]
            rs = rs[indxs]
        xs, rs = xs.tolist(), rs.tolist()
        while xs and centers.shape[0] < nr_samples:
            x_s = np.array(xs.pop(0))
            r_s = rs.pop(0)
            if (np.linalg.norm(x_s - centers, axis=-1) < (radiis)).any():
                continue
            centers = np.append(centers, x_s[None], axis=0)
            radiis = np.append(radiis, r_s)
            if tbar is not None:
                tbar.update(n=1)
    time_e_dist = time.time() - time_s
    hyper_planes = []
    time_s = time.time()
    if grow:
        centers_ = np.empty((0, centers.shape[1]))
        radiis_ = np.empty((0,))
        if verbose:
            iter_obj = tqdm.tqdm(zip(centers, radiis), total=radiis.size)
        else:
            iter_obj = zip(centers, radiis)

        for c, r_0 in iter_obj:
            sd = world.sdf(c, reduce=False)
            grads = world.grad(c, reduce=False)
            indxs = np.argsort(sd)
            sd = sd[indxs]
            grads = grads[indxs]
            ns = np.empty((0, c.shape[0]))
            ps = np.empty((0, c.shape[0]))
            for i, (r, g) in enumerate(zip(sd, grads)):
                n = g / np.linalg.norm(g)
                p = c - r * n
                is_inside = True
                if ns.size > 0 and is_inside:
                    signs = (ns * (p - ps)).sum(axis=1)
                    is_inside = (signs > 0).all()
                if is_inside:
                    ns = np.append(ns, n[None], axis=0)
                    ps = np.append(ps, p[None], axis=0)
            hyper_planes.append((ns, ps))
            grad = grads[0]
            grad_norm = np.linalg.norm(grad)
            if not np.isclose(grad_norm, 0):
                grad = grad / grad_norm
                x_s, r_s = steepest_descent_with_lims(
                    c, grad, world.cc.sdf, lim_l=world.lims[0], lim_u=world.lims[1], alpha=0.1
                )
                if r_s > r_0:
                    c = x_s
                    r_0 = r_s
            centers_ = np.append(centers_, c[None], axis=0)
            radiis_ = np.append(radiis_, r_0)
        centers, radiis = centers_, radiis_
    time_e_grow = time.time() - time_s
    return (time_e_dist, time_e_grow), centers, radiis, hyper_planes


def grow_radius(world, q, alpha=0.1):
    grad = world.grad(q)
    grad_norm = np.linalg.norm(grad)
    grad = grad / grad_norm
    x_s, r_s = steepest_descent_with_lims(
        q, grad, world.sdf, lim_l=world.lims[0], lim_u=world.lims[1], alpha=alpha
    )
    return x_s, r_s


def connect_within_hyperplanes(
        world,
        verts,
        radii,
        edges_mat,
        D,
        hyperplanes,
        verbose=False,
        radius_tol=0.0
):
    n = verts.shape[0]
    edges_transitions = {}
    iter_obj = tqdm.tqdm(list(range(n)), "Wiring") if verbose else range(n)
    for i in iter_obj:
        ns, ps = hyperplanes[i]
        # ns, ps : [M, C]
        # verts : [N, C]
        signs = (ns[None] * (verts[:, None] - ps[None])).sum(axis=-1).min(axis=-1)
        # [N, 1, C] x [1, M, C] -> [N, M, C]
        indxs, = np.nonzero(signs > 0)
        edges_,  = np.nonzero(edges_mat[i])
        if edges_.size:
            indxs_ = list(set(indxs) - set(edges_))
        else:
            indxs_ = list(set(indxs))
        v_i = np.r_[verts[i], radii[i]]
        for j in indxs_:
            # TODO: check already checked..
            if i == j or (i, j) in edges_transitions:
                continue
            v_j = np.r_[verts[j], radii[j]]
            status, transition_points = world.cc.collision_free_transition(
                v_i, v_j, radius_tol=radius_tol
            )
            if status:
                transition_points = np.vstack(transition_points[1:-1])
                connected = sphere_sequence_is_connected(transition_points[:, :-1], transition_points[:, -1])
                if connected:
                    edges_transitions[(i, j)] = transition_points
                    edges_transitions[(j, i)] = transition_points[::-1]
    return edges_transitions
