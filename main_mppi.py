import json
import math
import matplotlib as mpl
import matplotlib.pyplot as plt
from sim_config import ConfigSet
import jax
import jax.numpy as jnp
import equinox as eqx
from pic_control import PICSimulation
from plotting import make_plots, plot_pde_solution, plot_mode_diagnostics
import matplotlib.pyplot as plt
from utils import timer, _block_until_ready_pytree
from control import FourierModeActuator
from mppi_optimizer import MPPI

jax.config.update('jax_enable_x64', True)

import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"
#os.environ["CUDA_VISIBLE_DEVICES"] = "1"
#os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"

print(jax.devices())

sim_type = "1d1v"

with open("params.json", "r") as f:
    raw = json.load(f)

cfgs = ConfigSet.from_dict(raw)
params = cfgs[sim_type]

def running_loss(y):
    return None

def terminal_loss(y):
    return None

t0 = 0
t1 = 5.0

#key = jax.random.key(0)
# Start closer to instability onset so we can "see it" in projected trajectories

pic = PICSimulation(params.dim, params.boxsize, params.N_particles, params.N_mesh, params.n0, params.vb, params.vth, params.dt, t1, t0=0, higher_moments=False)

dt = params.dt
n_steps = int(jnp.floor((t1-t0) / dt))

key_ctrl = jax.random.key(0)
control = FourierModeActuator(params.dim, params.N_mesh, params.boxsize, n_modes_space=4, trajectory=n_steps, key=key_ctrl)

time_hor = 20.0
T_hor = int(time_hor/dt)
key = jax.random.key(42)
y0 = pic.create_y0_inner(key,control=control)
y0_red = (y0[0],y0[1],y0[2])
y0s = jnp.array([y0_red])
mppi = MPPI(T_hor=T_hor,N_iter=10,N_traj=5000,running_loss=running_loss,terminal_loss=terminal_loss,lam=0.02,sigma=0.3,gamma=5.0)

states, losses, control_final, control_opt = mppi.optimize(sim=pic,control=control,n_ics=0,y0s=y0s,key=jax.random.key(0))

t1 = time_hor

pic = PICSimulation(params.dim, params.boxsize, params.N_particles, params.N_mesh, params.n0, params.vb, params.vth, params.dt, t1, t0=0, higher_moments=True)

y0_test = (y0[0],y0[1],y0[2],y0[3],y0[4],jnp.zeros((400,3)))

pic = pic.run_simulation(y0_test,control=control_opt)

make_plots(pic,f"plots/1d1v/mppi_color_5",plot_Eext=True)

pic = PICSimulation(params.dim, params.boxsize, params.N_particles, params.N_mesh, params.n0, params.vb, params.vth, params.dt, t1, t0=0, higher_moments=True)

y0_test = (y0[0],y0[1],y0[2],y0[3],None,jnp.zeros((400,3)))

pic = pic.run_simulation(y0_test,control=None)

make_plots(pic,f"plots/1d1v/zir",plot_Eext=False)