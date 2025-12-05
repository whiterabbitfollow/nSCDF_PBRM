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
import cvxpy as cp

class Solver:

    def __init__(self, M, N):
        self.M = M
        self.N = N
        self.X = cp.Variable((M + 1, N))
        self.C = cp.Parameter((M, N))
        self.rs = cp.Parameter((M, ))
        objective = cp.norm(self.X[1:] - self.X[:-1], axis=1).sum()
        const = [
            cp.norm(self.X[1:-1] - self.C[:-1], axis=1) <= self.rs[:-1],
            cp.norm(self.X[1:-1] - self.C[1:], axis=1) <= self.rs[1:],
            self.X[0] == self.C[0],
            self.X[-1] == self.C[-1]
        ]
        self.problem = cp.Problem(cp.Minimize(objective), const)
        self.loss = np.nan

    def initialize(self):
        xs = np.linspace(0, 1, self.M)
        dx = 1 / (self.M-1)
        ddx = np.sqrt(self.N) * dx
        r = (ddx / 2) * 1.1
        C = xs[None].repeat(repeats=self.N, axis=0).T
        rs = np.ones(self.M,) * r
        self.check_constraint(C, rs)
        return self(C, rs)

    def check_constraint(self, C, rs):
        mask = np.linalg.norm(C[1:]-C[:-1], axis=1) < rs[1:] + rs[:-1]
        is_ok = mask.all()

    def __call__(self, C, rs):
        M_ = C.shape[0]
        if  M_ < self.M:
            missing_M = self.M - C.shape[0]
            C = np.vstack([C, C[-1][None].repeat(repeats=missing_M, axis=0)])
            rs = np.hstack([rs, rs[-1].repeat(repeats=missing_M)])
        elif M_ > self.M:
            raise RuntimeError(f"Got {M_} and compiled: {self.M}")
        self.C.value = C
        self.rs.value = rs
        self.loss = self.problem.solve(solver=cp.CLARABEL) # cp.MOSEK )
        path = self.X.value
        return path[np.r_[:M_, path.shape[0]-1]]


class SolversMany:

    def __init__(self, M_max, M_spacing, N):
        # TODO: error should be 0
        # self.M_min = M_min
        self.M_max = M_max
        self.M_spacing = M_spacing
        self.Ms = list(range(0, M_max + M_spacing, M_spacing))
        self._solvers = [Solver(m, N) for m in self.Ms[1:]]
        for s in self._solvers:
            s.initialize()

    def __call__(self, C, rs):
        M_ = C.shape[0]
        i = M_ / self.M_spacing
        if int(i) == i:
            i -= 1
        i = int(i)
        i = max(i, 0)
        return self._solvers[i](C, rs)
