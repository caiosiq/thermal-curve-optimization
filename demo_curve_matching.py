import sys
import os
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

# --- Imports ---
from matinverse import Geometry2D, BoundaryConditions, Fourier
from matinverse.inequalities import lengthscale
from src import (
    TwoPhaseTopology,
    SimulationManager, 
    OptimizationManager,
    Silicon,
    Vacuum,
    Port,
    PortRegion,
    InputParameter,
    InputSpace,
    SaturationObjective,
    GainObjective,
    PowerRatioObjective,
    WeightedSumObjective,
    VisualizationManager
)

# --- 1. Setup Geometry ---
Nx, Ny = 50, 50
Lx, Ly = 1e-4, 1e-4
nodesx = jnp.linspace(0, Lx, Nx+1)
nodesy = jnp.linspace(0, Ly, Ny+1)
geo = Geometry2D(nodesx, nodesy)

# --- 2. Define Topology & Materials ---
silicon = Silicon()
vacuum = Vacuum()
topology = TwoPhaseTopology(silicon, vacuum)

# --- 3. Define Inputs ---
T_source = InputParameter("T_source", jnp.linspace(350, 400, 10))
T_gate = InputParameter("T_gate", jnp.linspace(350, 400, 5))
input_space = InputSpace([T_source, T_gate])

# --- 4. Define Ports ---
port_source = Port(
    name="Source",
    regions=[PortRegion(side="left", center=Ly/2, width=10*Ly/Ny)],
    value=T_source
)

port_drain = Port(
    name="Drain",
    regions=[PortRegion(side="right", center=Ly/2, width=10*Ly/Ny)],
    value=300.0
)

port_gate = Port(
    name="Gate",
    regions=[
        PortRegion(side="top", center=Lx/2, width=10*Lx/Nx),
        PortRegion(side="bottom", center=Lx/2, width=10*Lx/Nx)
    ],
    value=T_gate
)

ports = [port_source, port_drain, port_gate]

# --- 5. Simulation Manager ---
# Setup now includes environment config directly
sim_manager = SimulationManager(
    geo, 
    topology, 
    nodesx, 
    nodesy,
    ports=ports,
    input_space=input_space,
    rad_loss=True,
    k_designs=1
)

# bcs_setup_fn is no longer needed externally

# --- 6. Define Objectives ---
# Note: Objectives still take sim_manager and input_space for now as they use it for flux extraction logic
obj_saturation = SaturationObjective(sim_manager, input_space, target_port=port_drain, input_axis_param="T_source")
obj_gain = GainObjective(sim_manager, input_space, target_port=port_drain, control_axis_param="T_gate")
obj_power = PowerRatioObjective(sim_manager, input_space, numerator_port=port_gate, denominator_port=port_source, max_ratio=0.01)

total_objective = WeightedSumObjective(
    objectives=[obj_saturation, obj_gain, obj_power],
    weights=[1.0, 1.0, 10.0]
)

# --- 7. Visualization Setup ---
viz_manager = VisualizationManager(sim_manager)

# --- 8. Optimization Setup ---
# OptimizationManager is now simpler to initialize
opt_manager = OptimizationManager(
    simulation_manager=sim_manager,
    design_objective=total_objective
)

R = 8 
lengthscale_constraint, transform = lengthscale(geo, R, SSP2=True, normalize_at_border=True)
opt_manager.set_projection_filter(transform)

betas = [1, 2, 4]
epsilons = [1e-1] * len(betas)
maxevals = [10] * len(betas)

print("Starting Optimization...")
try:
    # Run Optimization
    # k_designs is handled by sim_manager, but opt_manager.run signature might still take it or infer it?
    # Let's check opt_manager.run signature. It takes k_designs.
    # We can pass sim_manager.k_designs
    k_designs = sim_manager.k_designs
    
    final_design, state = opt_manager.run(k_designs, betas, epsilons, maxevals)
    print("Optimization Completed.")
    
    # --- 9. Final Analysis & Visualization ---
    
    # Prepare figure for final results
    # 1. Loss History
    # 2. Final Design Topology
    # 3. Performance Curves (Flux vs Input)
    
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    
    # Plot Loss History
    history = {'loss': state.get('f', [])}
    viz_manager.plot_optimization_history(history, ax=axes[0])
    
    # Plot Final Design
    # Need to project it first as in the optimization loop
    # Standardized on 'x' or 'rho' now
    if 'x' in final_design:
        final_rho_raw = final_design['x']
    elif 'rhos' in final_design:
        final_rho_raw = final_design['rhos']
    else:
        # Fallback
        final_rho_raw = final_design.get('xs', None)
        
    # Project
    beta_final = betas[-1]
    
    if final_rho_raw is not None:
        if final_rho_raw.ndim == 4:
             # Map over k and C
             project_fn = lambda x: transform(x, beta_final)
             def project_multi_channel(channels):
                 return jax.vmap(project_fn)(channels)
             final_rho = jax.vmap(project_multi_channel)(final_rho_raw)
        elif final_rho_raw.ndim == 3:
             # Legacy case or simple k, Nx, Ny
             final_rho = jax.vmap(lambda x: transform(x, beta_final))(final_rho_raw)
        else:
             # Handle multi-channel projection if needed
             final_rho = final_rho_raw
             
        # Update the design dict with projected density for final analysis
        final_design_projected = final_design.copy()
        final_design_projected['rhos'] = final_rho 
        
        # Viz manager uses rhos directly now or we pass it
        viz_manager.plot_design(final_design_projected, ports=ports, ax=axes[1], title="Final Optimized Topology")
        
        # Plot Performance Curves
        # We need to pass a FULL design dict to plot_curve_analysis, with projected density
        final_design_projected = final_design.copy()
        final_design_projected['rhos'] = final_rho 
        
        # Viz manager plot_curve_analysis might need update if it relied on bcs_setup_fn passed externally?
        # Let's check visualization.py later if needed, but for now we pass explicit args if it asks for them.
        # It usually takes bcs_setup_fn. 
        # Since we removed it, we can pass a lambda that just returns (sim_manager.bcs, None) or update viz manager.
        # But wait, we want to run analysis on the final design.
        # The viz_manager uses sim_manager internally.
        
        # For now, let's create a dummy bcs_setup_fn that just returns the internal bcs
        def dummy_bcs_setup(man):
            return man.bcs, {}
            
        viz_manager.plot_curve_analysis(
            design_variable=final_design_projected,
            ax=axes[2],
            objectives=total_objective
        )
    else:
        print("Could not find density variable in final design.")
    
    plt.tight_layout()
    plt.savefig('optimization_results.png')
    print("Results saved to optimization_results.png")

except Exception as e:
    import traceback
    traceback.print_exc()
    print(f"Optimization failed or not run: {e}")
    # Fallback to verify setup if optimization fails (e.g. missing matinverse)
    print("Generating setup check instead...")
    
    # We need an initial design to plot if optimization failed
    # Create a dummy one
    # 4D shape for rhos
    initial_design = {'rhos': jnp.full((k_designs, 1, Nx, Ny), 0.5)}
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    viz_manager.plot_design(initial_design, ports=ports, ax=axes[0], title="Problem Setup & Initial Design")
    # viz_manager.visualize_objectives(total_objective, ax=axes[1]) # Might fail if sim not run
    plt.tight_layout()
    plt.savefig('setup_visualization.png')
    print("Setup visualization saved.")
