import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import jax.numpy as jnp
import jax
class VisualizationManager:
    def __init__(self, simulation_manager):
        self.sim_manager = simulation_manager
        self.geo = simulation_manager.geo
        self.topology = simulation_manager.topology

    def plot_setup(self, ax=None, show_grid=False, title="Simulation Setup"):
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 8))
        
        Lx = self.sim_manager.nodesx[-1]
        Ly = self.sim_manager.nodesy[-1]
        
        rect = patches.Rectangle((0, 0), Lx, Ly, linewidth=2, edgecolor='black', facecolor='none')
        ax.add_patch(rect)
        pass 

    def plot_design(self, design,beta=None, axes=None, cmap='gray_r', title="Material Distribution"):
        # We need 2 plots: Design Map and Conductivity Curves
        if axes is None:
            fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={'width_ratios': [1, 1]})
        ax_design = axes[0]
        ax_curves = axes[1]
        # --- 1. Identify Materials and Assign Colors ---
        # We need to know which materials are in the topology.
        # Topology classes: TwoPhase (mat1, mat2), ThreePhase (mat1, mat2, mat3)
        # Generic approach: Check attributes.
        materials = []
        if hasattr(self.topology, 'mat1'): materials.append(self.topology.mat1)
        if hasattr(self.topology, 'mat2'): materials.append(self.topology.mat2)
        if hasattr(self.topology, 'mat3'): materials.append(self.topology.mat3)
        
        # Define a consistent palette
        # Mat1: Red, Mat2: Blue, Mat3: Green
        base_colors = ['#FF4136', '#0074D9', '#2ECC40', '#FF851B'] # Red, Blue, Green, Orange
        
        # --- 2. Plot Conductivity Curves (Right Plot) ---
        T_range = jnp.linspace(300, 1000, 100)
        
        for i, mat in enumerate(materials):
            color = base_colors[i % len(base_colors)]
            
            # Check for params in design
            # Key: 'mat{i+1}_params'
            param_key = f'mat{i+1}_params'
            params_arr = design.get(param_key)
            
            # We need to plot k(T).
            # If params exist, they are (k_designs, ...). 
            # We plot curves for all designs with transparency.
            
            label_added = False
            
            # If params_arr is None, we use default params (None)
            if params_arr is None:
                k_tensor = jax.vmap(lambda t: mat.get_conductivity(t, None))(T_range)
                k_scalar = k_tensor[:, 0, 0] # Isotropic usually
                ax_curves.plot(T_range, k_scalar, color=color, linewidth=3, label=f"Mat {i+1}")
            else:
                # Iterate over designs (limit to first 10 to avoid clutter if huge batch)
                num_to_plot = min(params_arr.shape[0], 10)
                for k in range(num_to_plot):
                    p = params_arr[k]
                    k_tensor = jax.vmap(lambda t: mat.get_conductivity(t, p))(T_range)
                    k_scalar = k_tensor[:, 0, 0]
                    
                    lbl = f"Mat {i+1}" if not label_added else None
                    ax_curves.plot(T_range, k_scalar, color=color, alpha=0.5, linewidth=2, label=lbl)
                    label_added = True
                    
        ax_curves.set_xlabel("Temperature (K)")
        ax_curves.set_ylabel("Conductivity (W/mK)")
        ax_curves.set_title("Material Properties")
        ax_curves.grid(True, alpha=0.3)
        ax_curves.legend()

        # --- 3. Plot Design Map (Left Plot) ---
        ports = self.sim_manager.ports
        
        rhos_raw = design['rhos']
        rhos_proj = self.topology.project_design(rhos_raw, beta)
        
        # Combine designs
        k_designs = rhos_proj.shape[0]
        weights = 2 ** np.arange(k_designs) 
        weights_reshaped = jnp.array(weights).reshape(-1, 1, 1, 1)
        rhos_combined = jnp.sum(rhos_proj * weights_reshaped, axis=0) / jnp.sum(weights_reshaped)
        
        X, Y = np.meshgrid(self.sim_manager.nodesx, self.sim_manager.nodesy, indexing='ij')
        
        # Use RGB mapping based on the materials colors
        # We need to replicate the mixing logic of the topology to mix the colors.
        
        # Colors as RGB arrays
        import matplotlib.colors as mcolors
        rgb_colors = [jnp.array(mcolors.to_rgb(c)) for c in base_colors]
        
        # Logic depends on topology type
        # rhos_combined is (C, Nx, Ny)
        
        # Initialize Pixel Map (Nx, Ny, 3)
        # Default to Black or White? Or Mat2/Mat3?
        # Let's infer from topology structure.
        
        num_fields = self.topology.get_num_density_fields()
        
        if num_fields == 1:
            # Two Phase: Mat1 (r=1) and Mat2 (r=0)
            # r = rhos_combined[0]
            r = rhos_combined[0, :, :, None] # (Nx, Ny, 1)
            
            c1 = rgb_colors[0] # Mat1
            c2 = rgb_colors[1] # Mat2
            
            # Mix: val = r * k1 + (1-r) * k2
            # So Color = r * C1 + (1-r) * C2
            final_color = r * c1 + (1.0 - r) * c2
            
            # Setup Legend for Map
            from matplotlib.lines import Line2D
            custom_lines = [Line2D([0], [0], color=base_colors[0], lw=4),
                            Line2D([0], [0], color=base_colors[1], lw=4)]
            ax_design.legend(custom_lines, [f'Mat 1: {type(materials[0]).__name__}', f'Mat 2: {type(materials[1]).__name__}'], loc='upper right')
            
        elif num_fields == 2:
            # Three Phase: Mat1, Mat2, Mat3
            # r1 = rhos[0], r2 = rhos[1]
            r1 = rhos_combined[0, :, :, None]
            r2 = rhos_combined[1, :, :, None]
            
            c1 = rgb_colors[0]
            c2 = rgb_colors[1]
            c3 = rgb_colors[2]
            
            # Logic: mix = (r1 * k1 + (1-r1) * k2) * r2 + (1-r2) * k3
            # So Color = (r1 * C1 + (1-r1) * C2) * r2 + (1-r2) * C3
            
            final_color = (r1 * c1 + (1.0 - r1) * c2) * r2 + (1.0 - r2) * c3
            
            custom_lines = [Line2D([0], [0], color=base_colors[0], lw=4),
                            Line2D([0], [0], color=base_colors[1], lw=4),
                            Line2D([0], [0], color=base_colors[2], lw=4)]
            ax_design.legend(custom_lines, [f'Mat 1: {type(materials[0]).__name__}', f'Mat 2: {type(materials[1]).__name__}', f'Mat 3: {type(materials[2]).__name__}'], loc='upper right')
            
        else:
            # Fallback for N phases
            final_color = jnp.zeros((X.shape[0], X.shape[1], 3))
        
        # Clip
        final_color = jnp.clip(final_color, 0.0, 1.0)
        
        # Transpose for imshow (y, x, 3)
        final_color_plot = np.transpose(final_color, (1, 0, 2))
        
        ax_design.imshow(final_color_plot, origin='lower', extent=[0, self.sim_manager.nodesx[-1], 0, self.sim_manager.nodesy[-1]])
        
        if ports:
            for port in ports:
                self._draw_port(ax_design, port)

        ax_design.set_aspect('equal')
        ax_design.set_title(title)
        ax_design.set_xlabel("X (m)")
        ax_design.set_ylabel("Y (m)")
        
        return axes

    def _draw_port(self, ax, port):
        color_map = {'Source': 'red', 'Drain': 'blue', 'Gate': 'green'}
        color = color_map.get(port.name, 'orange')
        arrow_props = dict(facecolor=color, edgecolor=color, shrink=0.05, alpha=0.8)
        
        # Iterate over all regions of the port
        for region in port.regions:
            if region.side == 'left':
                x = 0
                y = region.center - region.width/2
                w = self.sim_manager.nodesx[-1] * 0.02 
                h = region.width
                rect = patches.Rectangle((x, y), w, h, color=color, alpha=0.7)
                ax.add_patch(rect)
                
                if port.name == 'Source':
                    ax.annotate('', xy=(x + w*2, region.center), xytext=(x - w*2, region.center), arrowprops=arrow_props)
                
                ax.text(x - w*2, region.center, port.name, verticalalignment='center', horizontalalignment='right', color=color, fontsize=9, fontweight='bold')
                
            elif region.side == 'right':
                x = self.sim_manager.nodesx[-1]
                y = region.center - region.width/2
                w = self.sim_manager.nodesx[-1] * 0.02
                h = region.width
                rect = patches.Rectangle((x-w, y), w, h, color=color, alpha=0.7)
                ax.add_patch(rect)
                
                if port.name == 'Drain':
                    ax.annotate('', xy=(x + w*3, region.center), xytext=(x - w, region.center), arrowprops=arrow_props)
                    
                ax.text(x + w*3, region.center, port.name, verticalalignment='center', horizontalalignment='left', color=color, fontsize=9, fontweight='bold')
                
            elif region.side == 'top':
                x = region.center - region.width/2
                y = self.sim_manager.nodesy[-1]
                w = region.width
                h = self.sim_manager.nodesy[-1] * 0.02
                rect = patches.Rectangle((x, y-h), w, h, color=color, alpha=0.7)
                ax.add_patch(rect)
                ax.text(region.center, y + h*2, port.name, horizontalalignment='center', verticalalignment='bottom', color=color, fontsize=9, fontweight='bold')
                
            elif region.side == 'bottom':
                x = region.center - region.width/2
                y = 0
                w = region.width
                h = self.sim_manager.nodesy[-1] * 0.02
                rect = patches.Rectangle((x, y), w, h, color=color, alpha=0.7)
                ax.add_patch(rect)
                ax.text(region.center, y - h*2, port.name, horizontalalignment='center', verticalalignment='top', color=color, fontsize=9, fontweight='bold')

    def visualize_objectives(self, objective, ax=None):
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
            
        if hasattr(objective, 'objectives'):
            names = [obj.name for obj in objective.objectives]
            weights = objective.weights
            
            labels = []
            for obj in objective.objectives:
                desc = getattr(obj, 'description', '')
                if desc:
                    desc = f" ({desc})"
                labels.append(f"{obj.name}{desc}")
            
            y_pos = np.arange(len(names))
            bars = ax.barh(y_pos, weights, align='center', color=['#FF9999', '#66B2FF', '#99FF99', '#FFCC99'][:len(names)])
            ax.set_yticks(y_pos)
            ax.set_yticklabels(labels, fontweight='bold')
            ax.invert_yaxis() 
            ax.set_xlabel('Objective Weight', fontsize=12)
            ax.set_title('Optimization Goals & Priorities', fontsize=14)
            
            for i, v in enumerate(weights):
                ax.text(v + max(weights)*0.01, i, str(v), color='black', va='center')
                
        else:
            ax.text(0.5, 0.5, f"Single Objective: {objective.name}", 
                    horizontalalignment='center', verticalalignment='center')
            ax.axis('off')
            
        return ax
    
    def plot_optimization_history(self, state, ax=None):
        """
        Plots the loss history.
        history: Dictionary of lists, e.g. {'loss': [...], 'Saturation': [...]}
        """
        loss = state['objective_function']
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(loss, label='Total Loss', linewidth=3, color='black')
                
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss Value')
        ax.set_title('Optimization Convergence')
        ax.legend()
        ax.grid(True, which='both', linestyle='--', alpha=0.7)
        ax.set_yscale('log') # Log scale is often better for convergence
        
        return ax
    
    def plot_structure_analysis(self, design_dict,objective, design_idx=0):
        """
        Runs a simulation on the final design and visualizes the key curves associated with the objectives.
        
        Args:
            design_variable: The design topology to analyze.
            ax: Matplotlib axis.
            objectives: Optional list of objectives to guide what curves to plot. 
                       If None, tries to use the one from optimization manager or generic plotting.
        """
        # 1. Retrieve environment from Sim Manager
        # No need for external bcs_setup_fn, input_space, or ports
        # The simulation manager handles all this internally now.
        
        # 2. Run simulation
        # Note: run_simulation automatically uses internal bcs and batch_dims if not provided.
        # We assume k_designs=1 for analysis usually, or we handle the batch.

        # Run!
        
        # 3. Visualize Curves
        fields, _, _ = self.sim_manager.run_simulation(design_dict)
        objective.visualize(fields, design_idx)

