import json
from sim_config import ConfigSet
import jax
import jax.numpy as jnp
from pic_simulation import PICSimulation
from plotting import make_plots
import matplotlib.pyplot as plt
from utils import timer, _block_until_ready_pytree

jax.config.update('jax_enable_x64', True)

print(jax.devices())

sim_type = "2d2v"

with open("params.json", "r") as f:
    raw = json.load(f)

cfgs = ConfigSet.from_dict(raw)
params = cfgs[sim_type]

pic = PICSimulation(params.dim, params.boxsize, params.N_particles, params.N_mesh, params.n0, params.vb, params.vth, params.dt, params.t1, t0=0, higher_moments=True)

key = jax.random.key(42)
y0 = pic.create_y0(key)

@jax.jit
def give_rho(pic, y0):
    return pic.run_simulation(y0).rho

timed_sim = timer(lambda y0: give_rho(pic, y0))

rho0, t_run = timed_sim(y0)
_block_until_ready_pytree(rho0)   

times = []
for i in range(5):
    rho, t = timed_sim(y0)
    _block_until_ready_pytree(rho)
    times.append(t)
    print(f"run {i}: {t:.6f} s")
    print(f"We have a test rho value: {rho.flatten()[0]}")

print(f"mean run time: {sum(times)/len(times):.6f} s")

pic = pic.run_simulation(y0)

make_plots(pic,f"plots/{sim_type}/zir_timed")