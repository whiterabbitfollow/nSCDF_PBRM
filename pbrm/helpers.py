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


from scipy.spatial import distance_matrix
import numpy as np


def sort_transition_points(v_s, transition_points):
    distance = np.linalg.norm(v_s[:-1] - transition_points[:, :-1], axis=-1)
    i_sort = np.argsort(distance)
    return transition_points[i_sort]


def is_collision_free_bisection(x_s, x_e, sdf_func, transition_points=None, dist_tol=1e-2):
    r_s, r_e = sdf_func(np.vstack([x_s, x_e]))
    status = check_connection_with_bisection(x_s, r_s, x_e, r_e, sdf_func, points=transition_points, dist_tol=dist_tol)
    return status


def is_collision_free_bisection_new(
        v_s,
        v_e,
        sdf_func,
        transition_points=None,
        dist_tol=1e-2,
        radius_tol=0
):
    r_s, r_e = v_s[-1], v_e[-1]
    x_s, x_e = v_s[:-1], v_e[:-1]
    status = check_connection_with_bisection(x_s, r_s, x_e, r_e, sdf_func, points=transition_points, dist_tol=dist_tol, radius_tol=radius_tol)
    return status

def sphere_sequence_is_connected(centers, radiis):
    return (np.linalg.norm(centers[:-1] - centers[1:], axis=-1) < radiis[:-1] + radiis[1:]).all()


def check_connection_with_bisection(x_l, r_l, x_r, r_r, sdf_func, points=None, dist_tol=1e-2, radius_tol=0):
    direction = x_r - x_l
    dist = np.linalg.norm(direction)
    if dist < r_l + r_r:
        return True
    direction_n = direction / dist
    x_l_ = direction_n * r_l + x_l
    x_r_ = -direction_n * r_r + x_r
    x_m = (x_l_ + x_r_) / 2
    r_m = sdf_func(x_m)
    if points is not None:
        points.append(np.append(x_m, r_m))
    if r_m <= radius_tol:
        return False
    elif dist < dist_tol:
        return True
    dist_s_l = np.linalg.norm(x_l - x_m)
    connected_l = (dist_s_l - r_l - r_m) < 0
    if not connected_l:
        connected_l = check_connection_with_bisection(x_l, r_l, x_m, r_m, sdf_func, points, dist_tol=dist_tol, radius_tol=radius_tol)
    dist_s_r = np.linalg.norm(x_m - x_r)
    connected_r = (dist_s_r - r_r - r_m) < 0
    if connected_l and not connected_r:
        connected_r = check_connection_with_bisection(x_m, r_m, x_r, r_r, sdf_func, points, dist_tol=dist_tol, radius_tol=radius_tol)
    connected = connected_l and connected_r
    return connected

def steepest_descent(x, g, sdf_func, clip_func=None, alpha=0.1, max_steps=np.inf):
    f_x = sdf_func(x)
    cnt = 0
    trace = []
    while cnt < max_steps:
        cnt += 1
        if clip_func is not None:
            x_new = clip_func(x + alpha * g)
        else:
            x_new = x + alpha * g
        if np.isclose(x, x_new).all():
            break
        f_x_new = sdf_func(x_new)
        trace.append(np.r_[x_new, f_x_new])
        if f_x_new > f_x:
            f_x = f_x_new
            x = x_new
        else:
            break
    return x, f_x


def steepest_descent_with_lims(x, g, sdf_func, lim_l, lim_u, alpha=0.1, max_steps=np.inf):
    f_x = sdf_func(x)
    cnt = 0
    trace = []
    while cnt < max_steps:
        cnt += 1
        x_new = x + alpha * g
        f_x_new = sdf_func(x_new)
        trace.append(np.r_[x_new, f_x_new])
        within_lims = ((lim_l <= x_new) & (x_new <= lim_u)).all()
        if not within_lims:
            break
        if f_x_new > f_x:
            f_x = f_x_new
            x = x_new
        else:
            break
    return x, f_x



def compute_new_edges(verts, radiis, verts_new, radiis_new):
    M = verts.shape[0]
    verts_ = np.vstack([verts, verts_new])
    radiis_ = np.hstack([radiis, radiis_new])
    D = distance_matrix(verts_, verts_new)
    mask = D < (radiis_.reshape((-1, 1)) + radiis_new.reshape((1, -1)))
    edges_new = np.stack(np.nonzero(mask,), axis=-1)
    edges_new[:, 1] = edges_new[:, 1] + M
    m_ = edges_new[:, 0] < edges_new[:, 1]
    edges_new = edges_new[m_]
    return verts_, radiis_, edges_new



def get_edges_n_weights(xs, rs, include_mask=False):
    D = distance_matrix(xs, xs)
    R = rs[None] + rs[:, None]
    M = D < R
    edges = np.vstack(np.nonzero(M)).T
    mask = edges[:, 0] < edges[:, 1]
    edges = edges[mask]
    if not include_mask:
        return D, edges
    else:
        return D, edges, M
