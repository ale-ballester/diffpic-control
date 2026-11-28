import json
from sim_config import ConfigSet
import jax
import jax.numpy as jnp
from pic_simulation import PICSimulation
from plotting import make_plots, plot_pde_solution
import matplotlib.pyplot as plt
from utils import timer, _block_until_ready_pytree
from control import FourierModeActuator

jax.config.update('jax_enable_x64', True)

print(jax.devices())

sim_type = "2d2v"

with open("params.json", "r") as f:
    raw = json.load(f)

cfgs = ConfigSet.from_dict(raw)
params = cfgs[sim_type]

key_ctrl = jax.random.key(0)
E_control = FourierModeActuator(params.dim, params.N_mesh, params.boxsize, n_modes_space=3, key=key_ctrl)

print(E_control().shape)

pic = PICSimulation(params.dim, params.boxsize, params.N_particles, params.N_mesh, params.n0, params.vb, params.vth, params.dt, params.t1, t0=0, higher_moments=True)

key = jax.random.key(42)
y0 = pic.create_y0(key)

pic = pic.run_simulation(y0,control=E_control)

make_plots(pic,f"plots/{sim_type}/resp",plot_Eext=True)