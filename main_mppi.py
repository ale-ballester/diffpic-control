import json
from sim_config import ConfigSet
import jax
import jax.numpy as jnp
from pic_control import PICSimulation
from plotting import make_plots, plot_pde_solution
import matplotlib.pyplot as plt
from utils import timer, _block_until_ready_pytree
from control import FourierModeActuator
from mppi_optimizer import MPPI

jax.config.update('jax_enable_x64', True)

print(jax.devices())

sim_type = "1d1v"

with open("params.json", "r") as f:
    raw = json.load(f)

cfgs = ConfigSet.from_dict(raw)
params = cfgs[sim_type]

key_ctrl = jax.random.key(0)

def running_loss(y):
    return None

t0 = 0
t1 = 5.0

pic = PICSimulation(params.dim, params.boxsize, params.N_particles, params.N_mesh, params.n0, params.vb, params.vth, params.dt, t1, t0=0, higher_moments=False)

dt = params.dt
n_steps = int(jnp.floor((t1-t0) / dt))

control = FourierModeActuator(params.dim, params.N_mesh, params.boxsize, n_modes_space=10, trajectory=n_steps, key=key_ctrl)

key = jax.random.key(0)
y0_inner = pic.create_y0_inner(key,control=control)

pos,vel,acc,_,_,_ = y0_inner

y0 = jnp.array([pos,vel,acc])

time_hor = 10
T_hor = int(time_hor/dt)
mppi = MPPI(T_hor=T_hor,N_iter=10,N_traj=1000,running_loss=running_loss,lam=0.05,sigma=1.0*jnp.ones((20,20)))

states, losses, control_final, control_opt = mppi.optimize(sim=pic,control=control,n_ics=1,key=jax.random.key(0))

print(losses)

print(control_opt.params)

pic = PICSimulation(params.dim, params.boxsize, params.N_particles, params.N_mesh, params.n0, params.vb, params.vth, params.dt, time_hor, t0=0, higher_moments=True)

pic = pic.run_simulation(y0_inner,control=control_opt)

make_plots(pic,f"plots/mppi/test1",plot_Eext=True)

plt.plot(losses)