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


import heapq
import time
from typing import List
import pickle

import networkx as nx
import numpy as np
from numba import jit

from scipy.spatial import distance_matrix

from pbrm.helpers import sphere_sequence_is_connected
from pbrm.offline import compute_roadmap


@jit(nopython=True)
def a_star_plan(edges_mat : List[List[int]], distance_mat, i_start, i_goal) -> List[int]:
    queue = [(distance_mat[i_start, i_goal], i_start)]
    M = distance_mat.shape[0]
    g = np.ones((M,)) * np.inf
    g[i_start] = 0
    parent = [-1] * M
    closed = [False] * M
    while queue:
        _, i = heapq.heappop(queue)
        closed[i] = True
        if i == i_goal:
            j = i
            indxs = [j]
            while j != i_start:
                j = parent[j]
                indxs.append(j)
            return indxs[::-1]
        indxs, = np.nonzero(edges_mat[i, :])
        # TODO: vectorize?
        for j in indxs:
            if j == i or closed[j]:
                continue
            cost_to_j = g[i] + distance_mat[i, j]
            if cost_to_j < g[j]:
                g[j] = cost_to_j
                heapq.heappush(queue, (cost_to_j + distance_mat[j, i_goal], j))
                parent[j] = i


@jit(nopython=True)
def compute_dist(cs, qs):
    M, N = cs.shape[0], qs.shape[0]
    out = np.empty((N, M))
    for i in range(N):
        diff = cs - qs[i]
        out[i] = np.sqrt(np.square(diff).sum(axis=-1))
    return out


@jit(nopython=True)
def simple_shortcut(M):
    i = 0
    indxs_path = [i]
    i_last = M.shape[0] - 1
    while True:
        m = M[i]
        indxs, = np.nonzero(m)
        i_ = indxs.max()
        if i_ == i_last:
            indxs_path.append(i_)
            break
        elif i_ == i:
            break
        i = i_
        indxs_path.append(i)
    return indxs_path


class ProbabilisticBubbleRoadMap:

    def __init__(self, dim):
        simple_shortcut((np.eye(100) == 1)) # TMP
        self.dim = dim
        self.edges_transitions = {}
        self.nr_verts = 0
        self.nr_edges = 0
        self.cs = np.empty((0, dim))
        self.rs = np.empty((0, ))
        self.M = np.empty((0, 0), dtype=bool)
        self.D = np.empty((0, 0))

    def compute_road_map(self, world, *args, **kwargs):
        self.stats, verts, rs, M, D, edges_transitions = compute_roadmap(
            world, *args, **kwargs
        )
        self.set_roadmap(centers=verts, radiis=rs, D=D, M=M, edges_transitions=edges_transitions)

    def initialize_jit(self, world):
        # TODO: need to do in better way...
        nodes = list(range(self.cs.shape[0]))
        i_start, i_goal = np.random.choice(nodes, size=2, replace=False)
        q_s = self.cs[i_start]
        q_g = self.cs[i_goal]
        self.solve_query(world, q_s, q_g, max_nr_nn=0)

    def get_roadmap_properties(self, world, nr_samples_cov_est=10_000):
        edges = self.get_edges()
        nr_comps = self.get_number_components()
        cov = self.estimate_coverage(
            nr_samples=nr_samples_cov_est, sample_free_func=world.sample_coll_free
        )
        return {
            **{
                "cov": cov,
                "nr_comps": nr_comps,
                "nr_verts": self.nr_verts,
                "nr_edges": edges.shape[0],
                "coverage": cov
            },
            **self.stats
        }

    def dump(self, p):
        with p.open("wb") as fp:
            pickle.dump(
                {n: getattr(self, n) for n in ("cs", "rs", "M", "D", "edges_transitions")}, fp
            )

    def load(self, p):
        with p.open("rb") as fp:
            data = pickle.load(
                fp
            )
        for n in ("cs", "rs", "M", "D", "edges_transitions"):
            setattr(self, n, data[n])
        self.nr_verts = self.cs.shape[0] - 2

    def get_edges(self):
        edges = np.vstack(np.nonzero(self.M)).T
        mask = edges[:, 0] < edges[:, 1]
        edges = edges[mask]
        return edges

    def get_number_components(self):
        return len(self.get_components())

    def get_components(self):
        edges = self.get_edges()
        graph = nx.from_edgelist(edges)
        return list(nx.connected_components(graph))

    def estimate_coverage(self, nr_samples, sample_free_func, return_unconnected=False):
        points_s = sample_free_func(size=nr_samples, with_radius=True)
        centers_s = points_s[:, :-1]
        radiis_s = points_s[:, -1]
        m = distance_matrix(centers_s, self.cs) < (radiis_s[:, None] + self.rs[None])
        # points_s = sample_free_func(size=nr_samples, with_radius=False)
        # m = distance_matrix(points_s, self.verts) < self.radiis[None]
        m = m.any(axis=1)
        coverage = m.sum() / m.size
        if return_unconnected:
            return coverage, points_s[~m]
        else:
            return coverage

    def estimate_visability(self, world, points_not_connected, return_non_viz=False):
        visable = []
        for p in points_not_connected:
            self.cs[-1] = p[:-1]
            self.rs[-1] = p[-1]
            self.set_query_edges()
            connected = self.connect_to_graph(world, i=self.nr_verts + 1, max_nr_nn=1)
            visable.append(connected)
        self.clear_query()
        if not return_non_viz:
            return sum(visable) / len(visable)
        else:
            visable = np.r_[visable]
            return sum(visable) / len(visable), points_not_connected[~visable]

    def set_roadmap(self, centers, radiis, D, M, edges_transitions=None):
        self.edges_transitions.clear()
        self.nr_verts = centers.shape[0]
        query_dim = 2
        self.cs = np.vstack([centers, np.zeros((2, self.dim))])
        self.rs = np.r_[radiis, 0, 0]
        self.M = np.pad(M, (0, query_dim))
        self.D = np.pad(D, (0, query_dim))
        self.edges_transitions = edges_transitions or {}
        for (i, j) in self.edges_transitions:
            self.M[i, j] = True
            self.M[j, i] = True

    def solve_query(
            self,
            world,
            q_s,
            q_g,
            max_nr_nn=10,
            r_tol_nn=0.0,
            clear=True,
            validate_connected=True
    ):
        time_s = time.time()
        query = np.vstack([q_s, q_g])
        self.cs[-2:] = query
        self.rs[-2] = world.cc.sdf(q_s)
        self.rs[-1] = world.cc.sdf(q_g)
        self.set_query_edges()
        start_connected = self.M[-2].any()
        goal_connected = self.M[-1].any()
        # time_s = time.time()
        if not start_connected:
            start_connected = self.connect_to_graph(
                world,
                i=self.nr_verts,
                max_nr_nn=max_nr_nn,
                r_tol_nn=r_tol_nn,
                validate_connected=validate_connected
            )
        if not goal_connected:
            goal_connected = self.connect_to_graph(
                world,
                i=self.nr_verts + 1,
                max_nr_nn=max_nr_nn,
                r_tol_nn=r_tol_nn,
                validate_connected=validate_connected
            )
        time_connect = time.time() - time_s
        # time_connect_graph = time.time() - time_s
        corridor = np.empty((0, self.dim))
        time_s = time.time()
        if goal_connected and start_connected:
            indxs = a_star_plan(self.M, self.D, i_start=self.nr_verts, i_goal=self.nr_verts + 1)
            indxs = [] if indxs is None else indxs
            corridor = np.c_[self.cs[indxs], self.rs[indxs]]
            corridor = self.insert_missing_edges(corridor, indxs)
        if clear:
            self.clear_query()
        time_sp = time.time() - time_s
        return (time_connect, time_sp), corridor

    def set_query_edges(self):
        qs, rs = self.cs[-2:], self.rs[-2:]
        dists = compute_dist(self.cs, qs)
        mask = dists < (self.rs[None] + rs[:, None])
        mask[0, -2] = False
        mask[1, -1] = False
        self.M[-2:] = mask
        self.M[:, -2:] = mask.T
        self.D[-2:] = dists
        self.D[:, -2:] = dists.T

    def connect_to_graph(self, world, i, max_nr_nn=10, r_tol_nn=0.0, validate_connected=False):
        distance_ = self.D[i] - (self.rs + self.rs[i])
        v = np.r_[self.cs[i], self.rs[i]]
        indxs_srt = np.argsort(distance_)
        nr_connected = 0
        for j in indxs_srt[:max_nr_nn]:
            if j == i:
                continue
            v_j = np.r_[self.cs[j], self.rs[j]]
            status, transition_points = world.cc.collision_free_transition(v, v_j, radius_tol=r_tol_nn)
            if status:
                transition_points = np.vstack(transition_points[1:-1])
                is_ok = (
                    (validate_connected and sphere_sequence_is_connected(transition_points[:, :-1], transition_points[:, -1]))
                    or
                    not validate_connected
                )
                if is_ok:
                    self.edges_transitions[(i, j)] = transition_points
                    self.edges_transitions[(j, i)] = transition_points[::-1]
                    self.M[i, j] = True
                    self.M[j, i] = True
                    nr_connected += 1
                else:
                    continue
            if nr_connected >= max_nr_nn:
                break
        return nr_connected > 0

    def insert_missing_edges(self, corridor, indxs):
        trans = []
        ks = []
        if len(indxs) > 0:
            for k, (i, j) in enumerate(zip(indxs[:-1], indxs[1:])):
                if (i, j) in self.edges_transitions:
                    trans.append(self.edges_transitions[(i, j)])
                    ks.append(k + 1)
        trans_flat = np.empty((0, self.dim + 1))
        insert_indxs = []
        for k, trans_i in zip(ks, trans):
            trans_flat = np.append(trans_flat, trans_i, axis=0)
            insert_indxs = np.append(insert_indxs, np.ones(len(trans_i)) * k)
        if len(insert_indxs) > 0:
            insert_indxs = insert_indxs.astype(int)
            corridor = np.insert(corridor, insert_indxs, trans_flat, axis=0)
            cs = corridor[:, :-1]
            rs = corridor[:, -1]
            D = np.linalg.norm(cs[:, None] - cs[None, :], axis=-1)
            R = rs[:, None] + rs[None, :]
            M = D < R
            indxs = simple_shortcut(M)
            if not (indxs[0] == 0 and indxs[-1] == rs.size-1):
                return corridor
            corridor = np.c_[cs[indxs], rs[indxs]]
        return corridor

    def clear_query(self):
        for i in (self.nr_verts, self.nr_verts+1):
            neighs, = np.nonzero(self.M[i])
            for j in neighs:
                if (i, j) in self.edges_transitions:
                    self.edges_transitions.pop((i, j))
                    self.edges_transitions.pop((j, i))
