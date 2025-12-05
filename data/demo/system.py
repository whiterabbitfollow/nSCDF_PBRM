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

from scipy.spatial.transform import Rotation

from manipulators.demo.man import DemoManipulator


def get_man():
    return DemoManipulator(scaled=True)


def make_sphere_obst(
        seed=None,
        r_work_space_min=0.2,
        r_work_space_max=0.6,
        r_radii_min=0.05,
        r_radii_max=0.1,
):
    if seed is not None:
        np.random.seed(seed)
    while True:
        r = np.random.uniform(r_work_space_min, r_work_space_max)
        r_obs = np.random.uniform(r_radii_min, r_radii_max)
        if r_work_space_min < (r - r_obs) and (r + r_obs) < r_work_space_max:
            phi_y = np.random.uniform(-np.pi / 4, np.pi / 4)
            R_y = Rotation.from_rotvec([0, phi_y, 0]).as_matrix()
            phi_z = np.random.uniform(-np.pi, np.pi)
            R_z = Rotation.from_rotvec([0, 0, phi_z]).as_matrix()
            p_obs = R_z @ R_y @ np.r_[r, 0, 0]
            break
    obst = trimesh.creation.icosphere(radius=r_obs)
    obst.apply_translation(p_obs)
    return np.r_[p_obs, r_obs], obst


if __name__ == "__main__":
    man = get_man()
    dims, obst = make_sphere_obst()
    scene = trimesh.Scene()
    man.add_to_scene(scene, q=np.r_[0, 0., -0.8])
    scene.add_geometry(trimesh.creation.icosphere(radius=0.1, face_colors=(255, 0, 0, 100)))
    scene.add_geometry(trimesh.creation.icosphere(radius=0.6, face_colors=(255, 0, 0, 100)))
    scene.add_geometry(obst)
    scene.add_geometry(trimesh.creation.axis())
    scene.show()