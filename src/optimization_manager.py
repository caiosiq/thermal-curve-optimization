import jax
import jax.numpy as jnp
try:
    from matinverse.optimizer import CCSAQ_Optimizer
    from matinverse.inequalities import lengthscale
except ImportError:
    pass
from .materials import TunableMaterial

class OptimizationManager:
    def __init__(self, simulation_manager, design_objective):
        """
        Args:
            simulation_manager: Initialized SimulationManager with internal environment setup.
            design_objective: The objective function to minimize.
        """
        self.sim_manager = simulation_manager
        self.objective = design_objective
        # self.bcs_setup_fn removed
        # self.input_config removed
        self.projection_filter = None

    def set_projection_filter(self, filter_fn):
        self.projection_filter = filter_fn

    def create_loss_function(self):
        # bcs and batch_dims are now handled internally by sim_manager
        
        @jax.jit
        def loss_function(variable, beta):
            # Prepare variables
            fields, _, _ = self.sim_manager.run_simulation(variable, beta=beta)
            
            if hasattr(self.objective, 'compute_loss_detailed'):
                loss, details = self.objective.compute_loss_detailed(fields)
                print_dic = {'loss': loss}
                print_dic.update(details) 
            else:
                loss = self.objective.compute_loss(fields) 
                print_dic = {'loss': loss}
            
            aux_dic = {'fields': fields}
            
            if loss.ndim > 0:
                loss = jnp.sum(loss)
            
            return loss, (print_dic, aux_dic)
            
        return loss_function

    def create_component_loss_function(self):
        """
        Creates a function that returns a dictionary of scalar losses for each component.
        """
        
        @jax.jit
        def component_loss(variable, beta):
            fields, _, _ = self.sim_manager.run_simulation(variable, beta=beta)
            
            if hasattr(self.objective, 'compute_loss_detailed'):
                _, details = self.objective.compute_loss_detailed(fields)
            else:
                loss = self.objective.compute_loss(fields)
                details = {getattr(self.objective, 'name', 'Objective'): loss}
            
            # Ensure all values are scalars for Jacobian computation
            scalar_details = {}
            for k, v in details.items():
                if hasattr(v, 'ndim') and v.ndim > 0:
                    scalar_details[k] = jnp.sum(v)
                else:
                    scalar_details[k] = v
                    
            return scalar_details
            
        return component_loss

    def run(self, betas, epsilons, maxevals):
        """
        Runs the optimization loop.
        
        Args:
            k_designs: Number of parallel designs to optimize.
            betas, epsilons, maxevals: Lists of optimization parameters.
        """
        Nx = self.sim_manager.nodesx.size - 1
        Ny = self.sim_manager.nodesy.size - 1
        k_designs = self.sim_manager.k_designs
        # 1. Get Initial Parameters and Bounds from Topology
        # The topology knows about materials and their bounds
        initial_variable, lower_bounds, upper_bounds = self.sim_manager.topology.get_initial_parameters(k_designs, Nx, Ny)
        
        loss_fn = self.create_loss_function()
        
        opt = CCSAQ_Optimizer(
            objective=loss_fn,
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            save_data='last'
        )
        
        # Add lengthscale constraint
        if self.projection_filter:
             pass 

        current_variable = initial_variable
        fullstate = {}

        for i, (beta, epsilon, maxeval) in enumerate(zip(betas, epsilons, maxevals)):
            print(f"Beta: {beta} | Epsilon: {epsilon}")
            
            current_variable, v = opt.minimize(
                params=(beta,),
                params_constraints=[(beta,), (beta, epsilon) if epsilon > 0 else None],
                maxeval=maxeval,
                x0=current_variable
            )
            
            # Line break at the end of every beta
            print("\n")
            
            for key in opt.state.keys():
                fullstate[key] = fullstate.get(key, []) + opt.state[key]

        return current_variable, fullstate
