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

import itertools

import numpy as np
import tqdm

def get_boundary_nodes(THS, M):
    shape = M.shape
    M = ~M
    M = np.pad(M, ((1, 1), (1, 1), (1, 1)), constant_values=True)
    mask_ = M.ravel()
    THS_ = np.pad(THS, ((1, 1), (1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    ths_ = THS_.reshape((-1, 3))
    shape_ = M.shape
    indxs = np.vstack(np.nonzero(M)).T
    m = ((1 <= indxs) & (indxs <= shape)).all(axis=-1)
    indxs = indxs[m]
    a = (0, -1, 1)
    transitions = np.vstack(list(itertools.product(a, a, a)))
    transitions = transitions[1:]
    indxs_f, indxs_neigh_f = get_edges_from_transitions(indxs, transitions, shape_)
    indxs_f_c, indxs_neigh_f_c = filter_edges(mask_, ths_, indxs_f, indxs_neigh_f)
    # indxs_f_f, indxs_neigh_f_f = get_edges_collision_free(mask_, ths_, indxs_f, indxs_neigh_f)
    verts, edges, verts_map = compile_graph(ths_, indxs_f_c, indxs_neigh_f_c)
    return verts, edges, verts_map


def compute_connected_graph(THS, M, coll_fre_func, verbose=False, return_bps=False, tol_nn=0.1):
    # M : mask with collision free
    shape = M.shape
    M = ~M  # invert so now collisions
    M = np.pad(M, ((1, 1), (1, 1), (1, 1)), constant_values=True)
    mask_ = M.ravel()
    THS_ = np.pad(THS, ((1, 1), (1, 1), (1, 1), (0, 0)), constant_values=np.nan)
    conf_dim = THS_.shape[-1]
    ths_ = THS_.reshape((-1, conf_dim))
    shape_ = M.shape
    indxs = np.vstack(np.nonzero(M)).T
    m = ((1 <= indxs) & (indxs <= shape)).all(axis=-1)
    indxs = indxs[m]
    a = (0, -1, 1)
    transitions = np.vstack(list(itertools.product(a, a, a)))
    transitions = transitions[1:]

    # indxs_f: indxs that are coll, indxs_neigh_f : neighbours
    indxs_f, indxs_neigh_f = get_edges_from_transitions(indxs, transitions, shape_)

    # indxs_f_c: indxs that are coll, indxs_neigh_f_c : neighbours that are in collision
    indxs_f_c, indxs_neigh_f_c = filter_edges(mask_, ths_, indxs_f, indxs_neigh_f)

    # indxs_f_f: indxs that are coll, indxs_neigh_f_f: neighbours that are in collision-free
    indxs_f_f, indxs_neigh_f_f = get_edges_collision_free(mask_, ths_, indxs_f, indxs_neigh_f)

    # compile a graph over all the collision vertices
    verts, edges, verts_map = compile_graph(ths_, indxs_f_c, indxs_neigh_f_c)

    # add collision verts, with no collision neighours
    indxs_no_coll_neighs = list(set(indxs_f_f) - set(indxs_f_c))
    if len(indxs_no_coll_neighs) > 0:
        verts_no_coll_neighs = ths_[indxs_no_coll_neighs]
        for i, j in enumerate(indxs_no_coll_neighs):
            verts_map[j] = i + verts.shape[0]
        verts = np.vstack([verts, verts_no_coll_neighs])
    # find the boundary nodes from the collision vertices with collision-free neighbours
    bps = compute_boundary_points(
        coll_fre_func,
        colls=ths_[indxs_f_f],
        frees=ths_[indxs_neigh_f_f],
        verbose=verbose,
        tol=tol_nn
    )
    # if not in list, then it has no collision neighours, therefore not added to the graph
    indxs_f_f_mapped = [verts_map[i] for i in indxs_f_f]
    # bps = ths_[indxs_neigh_f_f]
    verts, edges = add_edges_to_graph(verts, edges, indxs_f_f_mapped, bps)
    outs = (verts, edges, )
    if return_bps:
        outs = (verts, edges, bps)
    return outs


def get_edges_from_transitions(indxs, transitions, shape):
    nr_nn = transitions.shape[0]
    indxs_neighs = indxs.reshape((-1, 1, 3)) + transitions.reshape((1, -1, 3))
    indxs_neighs_ = indxs_neighs.reshape((-1, 3))
    multi_index_ = (indxs[:, 0], indxs[:, 1], indxs[:, 2])
    indxs_f = np.ravel_multi_index(multi_index_, shape).repeat(nr_nn)
    multi_index_neighs_ = (indxs_neighs_[:, 0], indxs_neighs_[:, 1], indxs_neighs_[:, 2])
    indxs_neigh_f = np.ravel_multi_index(multi_index_neighs_, shape)
    return indxs_f, indxs_neigh_f


def filter_edges(mask_padded, ths_padded, indxs_f, indxs_neigh_f):
    mask_neigh_in_coll = mask_padded[indxs_neigh_f] & np.isfinite(ths_padded[indxs_neigh_f]).all(axis=-1)
    indxs_neigh_coll_f = indxs_neigh_f[mask_neigh_in_coll]
    indxs_coll_f = indxs_f[mask_neigh_in_coll]
    return indxs_coll_f, indxs_neigh_coll_f


def compile_graph(ths_padded, indxs_coll_f, indxs_neigh_coll_f):
    edges = np.c_[indxs_coll_f, indxs_neigh_coll_f]
    edges_ = set()
    verts_indxs = set()
    for (i, j) in edges:
        if (i, j) in edges_ or (j, i) in edges_:
            continue
        edges_.add((i, j))
        verts_indxs.add(i)
        verts_indxs.add(j)
    verts_indxs = list(verts_indxs)
    verts = ths_padded[verts_indxs]
    verts_map = {j: i for i, j in enumerate(verts_indxs)}
    edges__ = [(verts_map[i], verts_map[j]) for i, j in edges_]
    return verts, edges__, verts_map


def get_edges_collision_free(mask_padded, ths_padded, indxs_f, indxs_neigh_f):
    mask_neigh_free = ~mask_padded[indxs_neigh_f] & np.isfinite(ths_padded[indxs_neigh_f]).all(axis=-1)
    indxs_neigh_free_f = indxs_neigh_f[mask_neigh_free]
    indxs_free_f = indxs_f[mask_neigh_free]
    return indxs_free_f, indxs_neigh_free_f


def compute_boundary_points(coll_free_func, frees, colls, tol=0.1, verbose=False):
    iter_o = tqdm.tqdm(list(zip(frees, colls)), desc="boundary points") if verbose else zip(frees, colls)
    bps = np.stack(
        [
            binary_search(q_free=f, q_coll=c, coll_free_func=coll_free_func, tol=tol)
            for f, c in iter_o
         ]
        , axis=0
    )
    return bps[:, 0] # TODO: decide which one to return


def add_edges_to_graph(verts, edges, indxs, verts_new):
    M = verts.shape[0]
    M_ = verts_new.shape[0]
    indxs_new = np.r_[M:M+M_]
    edges_new = np.c_[indxs, indxs_new]
    edges = np.vstack([edges, edges_new])
    verts = np.vstack([verts, verts_new])
    return verts, edges


def binary_search(q_free, q_coll, coll_free_func, tol=np.inf):
    free = q_free.copy()
    coll = q_coll.copy()
    dist = np.inf
    while dist > tol:
        dist = np.linalg.norm(free - coll, axis=-1) / 2
        middle = (free + coll) / 2
        collision = not coll_free_func(middle)
        if collision:
            coll = middle
        else:
            free = middle
    boundary_points = (free + coll) / 2
    return free, coll, boundary_points
