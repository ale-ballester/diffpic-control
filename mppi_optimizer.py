
import jax
import jax.numpy as jnp
import jax.nn as jnn
from jax_tqdm import scan_tqdm
import equinox as eqx

# TODO: Simulation and control wrappers to allow this MPPI implementation to generalize
# and abstract away from current PICSimulation and FourierModeActuator implementations

class MPPI(eqx.Module):
    T_hor: int
    N_iter: int
    N_traj: int
    lam: float
    sigma: jax.Array
    running_loss: callable

    def __init__(self, T_hor, N_iter, N_traj, running_loss, lam, sigma):
        self.T_hor = T_hor
        self.N_iter = N_iter
        self.N_traj = N_traj # multiplies the number of initial conditions
        self.lam = lam
        self.sigma = sigma
        self.running_loss = eqx.filter_jit(running_loss) # Takes the whole simulation state - including the control!
    
    def update_control_params(self,control,new_params):
        return eqx.tree_at(
            lambda s: (s.params),
            control,
            (new_params),
            is_leaf=lambda x: x is None,
        )
    
    def propagate_trajectory(self, sim, control, y0, key):
        # Propagate control trajectory
        control_shape = control.params.shape # should be (N_times,param_shape)
        control_shape_flatten = jnp.reshape(control.params,(control_shape[0],-1)).shape # (N_times,N_params)
        epsilons = jax.random.normal(key,control_shape_flatten).T
        #jax.debug.print("Epsilons flat: {x}", x=epsilons)
        #print("Epsilons flat shape: ", epsilons.shape)
        epsilons = (self.sigma @ epsilons).T
        #jax.debug.print("Epsilons: {x}", x=epsilons)
        epsilons = jnp.reshape(epsilons,control_shape)
        #print("Epsilons shape: ", epsilons.shape)
        #print("Control shape: ", control.params.shape)
        control_params_traj_noise = control.params + epsilons

        # This whole function is vmapped over y0s, so it might be inefficient to have a vmap for the control and then a vmap for trajectories
        control_traj = jax.vmap(lambda n: control(n=n,params=control_params_traj_noise), in_axes=0)(jnp.arange(sim.n_steps))

        #jax.debug.print("Control diff: {x}", x=jnp.max(jnp.abs(control_traj - control_params_traj_noise)))

        # Propagate state trajectory and compute total loss
        loss = sim.run_simulation_opt(y0, control_traj, self.running_loss)

        return loss, epsilons
    
    def mppi_iter(self, sim, control, y0s, key):
        keys = jax.random.split(key,num=self.N_traj)
        # Get trajectory losses
        losses, epsilons = jax.vmap(
            jax.vmap(self.propagate_trajectory, in_axes=(None,None,0,None)), in_axes=(None,None,None,0)
        )(sim,control,y0s,keys)
        #print("Losses shape 1: ", losses.shape)
        #print("Epsilons shape 1: ", epsilons.shape)
        losses = jnp.reshape(losses,(-1,))
        epsilons = jnp.reshape(epsilons, (-1,)+epsilons.shape[2:])
        #print("Losses shape 2: ", losses.shape)
        #print("Epsilons shape 2: ", epsilons.shape)
        min_loss = jnp.min(losses)
        losses = losses - min_loss # avoid exponential blow up

        # Compute trajectory weights
        weights = jnp.exp(-losses/self.lam)
        eta = jnp.sum(weights)
        weights = weights / eta

        # Control update
        #print("Updates shape: ", jnp.dot(epsilons.T,weights).T.shape)
        #print("Control for update shape: ", control.params.shape)
        #jax.debug.print("Updates values: {u}", u=jnp.dot(epsilons.T,weights).T)
        new_params = control.params + jnp.dot(epsilons.T,weights).T
        #print("New params: ", new_params)
        control = self.update_control_params(control,new_params)
        #jax.debug.print("New params in control: {c}", c=control.params.shape)
        return control
    
    def mppi_batch(self, sim, control, y0s, num, *, key):
        keys = jax.random.split(key,num=num)

        def control_iter(control,n):
            control = self.mppi_iter(sim,control,y0s,keys[n])
            return control, None
        
        control, _ = jax.lax.scan(control_iter, control, xs=jnp.arange(num), length=num)
        #jax.debug.print("New params in control (batch): {c}", c=control.params.shape)
        return control
    
    def roll(self,sim,current_states,key):
        y0s, control = current_states
        #print("control params in roll 0: ", control.params.shape)
        control = self.mppi_batch(sim, control, y0s, self.N_iter, key=key)
        loss = jax.vmap(sim.run_simulation_opt, in_axes=(0,None,None))(y0s, control.params, self.running_loss)
        loss = loss.mean()
        #print("control params in roll: ", control.params.shape)
        #print("len(y0): ", y0s.shape)
        u = control(n=jnp.arange(1)[0],params=control.params)
        new_states = jax.vmap(lambda y0: sim.step(y0,0,control_state=u), in_axes=(0,))(y0s)
        shifted_params = jnp.concatenate((control.params[1:],control.params[-1:]))
        shifted_control = self.update_control_params(control,shifted_params)
        return (new_states,shifted_control), (y0s,control.params[0],loss) # change control to shifted_control

    @eqx.filter_jit
    def optimize(self,sim,control,n_ics,key):
        key_ic, key = jax.random.split(key,num=2)
        keys = jax.random.split(key,num=self.T_hor)

        keys_ic = jax.random.split(key_ic,num=n_ics)
        y0s = jax.vmap(sim.create_y0, in_axes=0)(keys_ic)
        initial_state = (y0s,control)

        @scan_tqdm(self.T_hor)
        def roll_out(s,nk):
            n, k = nk
            return self.roll(sim,s,k)

        #roll(initial_state,keys_ic[0])
        
        final_state_control, histories = jax.lax.scan(roll_out, initial_state, xs=(jnp.arange(self.T_hor), keys), length=self.T_hor)

        _ , control = final_state_control
        states, opt_control_params, loss = histories

        return states, loss, control, self.update_control_params(control,opt_control_params)