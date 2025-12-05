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
import trimesh

from path_planning.misc import interpolate_equidistant_fixed_points
from path_planning.vis import render_path, render_sphere
from path_planning.world import World
from pbrm.planner import ProbabilisticBubbleRoadMap

from path_planning.convex_opt import SolversMany

seed = 0
world = World.make_demo_world(seed=seed)
cspace = world.get_cspace_mesh(nr_grid_points=100, pitch=0.025, pad_confs=None, f_name=f"world_cspace_{seed}.obj")
cspace = trimesh.smoothing.filter_humphrey(cspace)

query_nr = 1
for i in range(1 + query_nr):
    q_s, q_g = world.sample_non_trivial_query()

pbrm = ProbabilisticBubbleRoadMap(dim=3)
# Offline part, create roadamp
pbrm.compute_road_map(world, nr_samples=250, seed=0)

print(f"Start config: {np.array2string(q_s, precision=2)}")
print(f"Goal config: {np.array2string(q_g, precision=2)}")
# Need to compile code first, time...
_ = pbrm.solve_query(world, q_s, q_g)

(time_connect, time_sp), corridor = pbrm.solve_query(world, q_s, q_g)
if corridor.size == 0:
    print("Path not found!")
    exit()

print(f"Found path with {corridor.shape[0]} balls")
centers = corridor[:, :-1]
radii = corridor[:, -1]

# Class to solve convex optimization problem in corridor
solver = SolversMany(M_max=200, M_spacing=50, N=3)
time_s = time.time()
# Solve opt.problem -> resulting in short cutted path
path_sc = solver(centers, radii)
time_cp = time.time() - time_s
print(f"Times | connect graph: {time_connect * 1e3: 0.3f} ms, shortest path: {time_sp * 1e3: 0.3f} ms, solve convex opt: {time_cp * 1e3: 0.3f}")

# Show configuration space
scene = trimesh.Scene()
scene.add_geometry(cspace)
render_path(scene, centers, color=[255, 0, 0])
for c, r in zip(centers, radii):
    render_sphere(scene, c, r, color=[255, 0, 0, 100])
render_path(scene, path_sc, color=[0, 255, 0])
scene.show()

# Collision detect motion
path_sc = interpolate_equidistant_fixed_points(path_sc, nr_points=300)
is_collision_free = True
for q in path_sc:
    is_collision_free = world.is_collision_free_gt(q)
    if not is_collision_free:
        print("Collision detected!")
        break
if is_collision_free:
    print("Collision free motion!")

cnt = 0
def callback(s):
    global cnt
    man.update_scene(scene, path_sc[cnt], scene_data)
    cnt = (cnt + 1) % path_sc.shape[0]


# Show path planning problem in world space
man = world.man
scene = trimesh.Scene()
man.add_to_scene(scene, path_sc[0], color=[255, 0, 0, 100])
man.add_to_scene(scene, path_sc[-1], color=[0, 255, 0, 100])
scene_data = man.add_to_scene(scene, path_sc[0], geom_name_suffix="path")
world.render(scene)
scene.show(callback=callback)

