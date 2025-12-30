import jax
import jax.numpy as jnp
from abc import ABC, abstractmethod
import matplotlib.pyplot as plt
import numpy as np

class DesignObjective(ABC):
    @abstractmethod
    def compute_loss(self, fields, **kwargs):
        pass

    def visualize(self, fields, design_idx=0, ax=None):
        pass

class BaseAnalysisObjective(DesignObjective):
    def __init__(self, simulation_manager, input_space):
        self.sim_manager = simulation_manager
        self.input_space = input_space

    def get_port_flux(self, fields, port):
        """
        Returns reshaped flux grid: (k, N_param1, N_param2, ...)
        """
        flat_flux = self.sim_manager.compute_port_flux(fields, port)
        target_shape = (flat_flux.shape[0],) + self.input_space.grid_shape
        return flat_flux.reshape(target_shape)

    def visualize(self, fields, design_idx=0, ax=None):
        # This default implementation covers Saturation and Gain objectives
        # which share the "Flux vs Param" structure
        
        # Check if we have the necessary attributes
        if not hasattr(self, 'target_port') or not hasattr(self, 'axis_idx'):
            return
            
        target_port = self.target_port
        axis_idx = self.axis_idx 
        param = self.input_space.parameters[axis_idx]
        
        # Get flux grid (k, N1, N2...)
        flux_grid = self.get_port_flux(fields, target_port)
        # Select design
        flux_data = flux_grid[design_idx] # (N1, N2...)
        
        # Identify other dimensions
        dims = list(range(flux_data.ndim))
        dims.remove(axis_idx)
        other_dims = dims
        
        created_fig = False
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
            created_fig = True
        
        x_vals = param.values
        
        if len(other_dims) == 0:
            # 1D case
            ax.plot(x_vals, flux_data, 'o-', linewidth=2, label=f"{self.name}")
        else:
            # Multidimensional case - iterate over other dimensions
            # We assume 2D input space max for simple visualization
            if len(other_dims) == 1:
                other_axis = other_dims[0]
                other_param = self.input_space.parameters[other_axis]
                other_vals = other_param.values
                
                if axis_idx == 0:
                    # x is dim 0. Curves are cols (dim 1)
                    for i, val in enumerate(other_vals):
                        y_vals = flux_data[:, i]
                        ax.plot(x_vals, y_vals, label=f"{self.name} | {other_param.name}={val:.2f}")
                else:
                    # x is dim 1. Curves are rows (dim 0)
                    for i, val in enumerate(other_vals):
                        y_vals = flux_data[i, :]
                        ax.plot(x_vals, y_vals, label=f"{self.name} | {other_param.name}={val:.2f}")
                        
        ax.set_xlabel(f"{param.name}")
        ax.set_ylabel(f"Flux ({target_port.name})")
        # ax.set_title(f"Objective Analysis: {self.name}") # Title might be handled by caller
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if created_fig:
            plt.show()

class SaturationObjective(BaseAnalysisObjective):
    def __init__(self, simulation_manager, input_space, target_port, input_axis_param, 
                 slope_tolerance=0.05, min_current=100.0, steepness=1.0):
        """
        Active Saturation Score Objective.
        
        Calculates a score based on two criteria for every segment of the curve:
        1. Flatness: Slope should be close to 0. (Gaussian)
           Normalized by the global average slope (J_last - J_first) / (T_last - T_first).
        2. Existence: Current should be above min_current (absolute units W/m). (Sigmoid)
        
        Score = Mean(Flatness * Existence)
        Loss = 1.0 - Score
        
        Args:
            slope_tolerance: Width of the Gaussian for normalized slope (default 0.5).
            min_current: Threshold for the "Existence" check in W/m (default 100.0).
            steepness: Steepness of the sigmoid for the "Existence" check (default 1.0).
        """
        super().__init__(simulation_manager, input_space)
        self.target_port = target_port
        self.axis_idx = input_space.get_axis_index(input_axis_param)
        self.slope_tolerance = slope_tolerance
        self.min_current = min_current
        self.steepness = steepness
        self.name = f"ActiveSaturation({target_port.name}, {input_axis_param})"
        self.description = "Flat Response"

    def compute_loss(self, fields, **kwargs):
        flux_grid = self.get_port_flux(fields, self.target_port) 
        
        axis = self.axis_idx + 1
        
        # 1. Calculate derivatives
        param_vals = self.input_space.parameters[self.axis_idx].values
        
        # Calculate dI (diff along axis)
        dI = jnp.diff(flux_grid, axis=axis)
        
        # Calculate dx
        dx = jnp.diff(param_vals)
        
        # Reshape dx to broadcast
        shape_dx = [1] * flux_grid.ndim
        shape_dx[axis] = -1
        dx_reshaped = dx.reshape(shape_dx)
        
        raw_slope = dI / (dx_reshaped + 1e-9)
        
        # Normalize slope by the mean slope
        T_last = param_vals[-1]
        T_first = param_vals[0]
        avg_amplitude = jnp.mean(jnp.abs(flux_grid), axis=axis, keepdims=True)
        global_slope = avg_amplitude / (T_last - T_first + 1e-9)
        
        scale = jnp.abs(global_slope) + 1e-9        
        normalized_slope = raw_slope / scale
        
        # 2. Calculate Flatness Score (S_flat)
        # Gaussian: exp(-slope^2 / (2*sigma^2))
        s_flat = jnp.exp(- (normalized_slope**2) / (2 * self.slope_tolerance**2))
        
        # 3. Calculate Existence Score (S_exist)
        # Use average current of the segment (Absolute units)
        I_left = jnp.take(flux_grid, jnp.arange(flux_grid.shape[axis]-1), axis=axis)
        I_right = jnp.take(flux_grid, jnp.arange(1, flux_grid.shape[axis]), axis=axis)
        I_mid = (jnp.abs(I_left) + jnp.abs(I_right)) / 2.0
        
        # Sigmoid: 1 / (1 + exp(-k * (I - I_min)))
        s_exist = 1.0 / (1.0 + jnp.exp(-self.steepness * (I_mid - self.min_current)))
        
        # 4. Combine
        s_seg = s_flat * s_exist
        
        # 5. Mean Score
        # Average over the curve (axis) and any other batch dimensions (except the main design batch dim 0)
        mean_score = jnp.mean(s_seg, axis=tuple(range(1, s_seg.ndim)))
        
        # 6. Final Loss
        loss = 1.0 - mean_score
        
        return loss

class GainObjective(BaseAnalysisObjective):
    def __init__(self, simulation_manager, input_space, target_port, control_axis_param, smoothness = 1.0):
        super().__init__(simulation_manager, input_space)
        self.target_port = target_port
        self.axis_idx = input_space.get_axis_index(control_axis_param)
        self.name = f"Gain({target_port.name}, {control_axis_param})"
        self.smoothness = smoothness
    def compute_loss(self, fields, **kwargs):
        # 1. Get Flux
        raw_flux = self.get_port_flux(fields, self.target_port)
        axis = self.axis_idx + 1
        
        # 2. Apply Softplus (Rectification)
        # Smoothly maps (-inf, inf) -> (0, inf)
        # Ensures currents are positive for the ratio calculation.
        flux_rect = jax.nn.softplus(self.smoothness * raw_flux)
        
        # 3. Extract First (Min) and Last (Max) points explicitly
        # We use take() to extract the specific indices along the sweep axis.
        I_first = jnp.take(flux_rect, 0, axis=axis)
        I_last = jnp.take(flux_rect, -1, axis=axis)
        
        # 4. Compute Loss: Inverse Contrast Ratio
        # We want I_last >> I_first.
        # Ideally: I_first -> 0, I_last -> Large.
        # Loss -> 0.0.
        
        # Note: If I_last < I_first (wrong slope direction), the ratio will be > 1.0,
        # which acts as a heavy penalty compared to the target of 0.0.
        loss = I_first / (I_last + 1e-9)
        
        # 5. Average over batch dimensions
        return jnp.mean(loss)
class PowerRatioObjective(BaseAnalysisObjective):
    def __init__(self, simulation_manager, input_space, numerator_port, denominator_port, max_ratio=0.1):
        super().__init__(simulation_manager, input_space)
        self.num_port = numerator_port
        self.denom_port = denominator_port
        self.max_ratio = max_ratio
        self.name = f"PowerRatio({numerator_port.name}/{denominator_port.name})"
        self.description = "Efficiency"

    def compute_loss(self, fields, **kwargs):
        p_num = jnp.abs(self.get_port_flux(fields, self.num_port))
        p_denom = jnp.abs(jnp.mean(self.get_port_flux(fields, self.denom_port)))
        
        ratio = p_num / (p_denom + 1e-9)
        
        penalty = jnp.maximum(0.0, ratio - self.max_ratio)
        loss = jnp.mean(penalty**2, axis=tuple(range(1, penalty.ndim)))
        return loss

    def visualize(self, fields, design_idx=0, ax=None):
        num_port = self.num_port
        denom_port = self.denom_port
        
        flux_num = self.get_port_flux(fields, num_port)[design_idx]
        flux_denom = self.get_port_flux(fields, denom_port)[design_idx]
        
        # Avoid division by zero
        ratio = jnp.abs(flux_num) / (jnp.abs(flux_denom) + 1e-9)
        
        ndim = flux_num.ndim
        
        if ax is None:
             self._visualize_full(flux_num, flux_denom, ratio, ndim)
        else:
             self._visualize_simple(ratio, ndim, ax)

    def _visualize_full(self, flux_num, flux_denom, ratio, ndim):
        if ndim == 2:
            # 2D Input Space
            param1 = self.input_space.parameters[0]
            param2 = self.input_space.parameters[1]
            
            fig = plt.figure(figsize=(18, 10))
            gs = fig.add_gridspec(2, 3)
            
            # 1. Heatmap of Ratio
            ax_heat = fig.add_subplot(gs[:, 0])
            X, Y = np.meshgrid(param1.values, param2.values, indexing='ij')
            c = ax_heat.pcolormesh(X, Y, ratio, cmap='viridis', shading='auto')
            fig.colorbar(c, ax=ax_heat, label=f"Ratio")
            ax_heat.set_xlabel(param1.name)
            ax_heat.set_ylabel(param2.name)
            ax_heat.set_title(f"Power Ratio Heatmap")
            
            # 2. Curves vs Param 1 (multiple Param 2)
            ax_p1 = fig.add_subplot(gs[0, 1])
            ax_p1_denom = fig.add_subplot(gs[1, 1])
            
            indices = np.linspace(0, len(param2.values)-1, min(5, len(param2.values)), dtype=int)
            
            for i in indices:
                val = param2.values[i]
                lbl = f"{param2.name}={val:.1f}"
                ax_p1.plot(param1.values, jnp.abs(flux_num[:, i]), label=lbl)
                ax_p1_denom.plot(param1.values, jnp.abs(flux_denom[:, i]), label=lbl, linestyle='--')
                
            ax_p1.set_xlabel(param1.name)
            ax_p1.set_ylabel(f"|{self.num_port.name}|")
            ax_p1.set_title(f"Numerator vs {param1.name}")
            ax_p1.legend()
            ax_p1.grid(True)
            
            ax_p1_denom.set_xlabel(param1.name)
            ax_p1_denom.set_ylabel(f"|{self.denom_port.name}|")
            ax_p1_denom.set_title(f"Denominator vs {param1.name}")
            ax_p1_denom.grid(True)

            # 3. Curves vs Param 2 (multiple Param 1)
            ax_p2 = fig.add_subplot(gs[0, 2])
            ax_p2_denom = fig.add_subplot(gs[1, 2])
            
            indices_1 = np.linspace(0, len(param1.values)-1, min(5, len(param1.values)), dtype=int)
            
            for i in indices_1:
                val = param1.values[i]
                lbl = f"{param1.name}={val:.1f}"
                ax_p2.plot(param2.values, jnp.abs(flux_num[i, :]), label=lbl)
                ax_p2_denom.plot(param2.values, jnp.abs(flux_denom[i, :]), label=lbl, linestyle='--')
                
            ax_p2.set_xlabel(param2.name)
            ax_p2.set_ylabel(f"|{self.num_port.name}|")
            ax_p2.set_title(f"Numerator vs {param2.name}")
            ax_p2.legend()
            ax_p2.grid(True)
            
            ax_p2_denom.set_xlabel(param2.name)
            ax_p2_denom.set_ylabel(f"|{self.denom_port.name}|")
            ax_p2_denom.set_title(f"Denominator vs {param2.name}")
            ax_p2_denom.grid(True)
            
            plt.suptitle(f"Power Ratio Analysis: {self.name}", fontsize=16)
            plt.tight_layout()
            plt.show()
            
        elif ndim == 1:
            # 1D Case
            param1 = self.input_space.parameters[0]
            fig, ax = plt.subplots(figsize=(8, 6))
            ax.plot(param1.values, jnp.abs(flux_num), label=f"|{self.num_port.name}|")
            ax.plot(param1.values, jnp.abs(flux_denom), label=f"|{self.denom_port.name}|", linestyle='--')
            
            ax2 = ax.twinx()
            ax2.plot(param1.values, ratio, color='red', alpha=0.5, label="Ratio")
            ax2.set_ylabel("Ratio", color='red')
            
            ax.set_xlabel(param1.name)
            ax.set_ylabel("Power Flux")
            ax.set_title(f"Power Ratio Analysis: {self.name}")
            ax.legend(loc='upper left')
            ax2.legend(loc='upper right')
            ax.grid(True)
            plt.show()

    def _visualize_simple(self, ratio, ndim, ax):
        if ndim == 2:
            # Plot multiple lines of Ratio vs Param 1
            param1 = self.input_space.parameters[0]
            param2 = self.input_space.parameters[1]
            
            indices = np.linspace(0, len(param2.values)-1, min(3, len(param2.values)), dtype=int)
            for i in indices:
                val = param2.values[i]
                ax.plot(param1.values, ratio[:, i], label=f"{self.name} | Ratio ({param2.name}={val:.1f})")
        elif ndim == 1:
            param1 = self.input_space.parameters[0]
            ax.plot(param1.values, ratio, label=f"{self.name} | Ratio")
            
        ax.set_xlabel(self.input_space.parameters[0].name)
        ax.legend()

class CurveMatching(BaseAnalysisObjective):
    def __init__(self, simulation_manager, input_space, target_port, target_curve, loss_type='mse'):
        super().__init__(simulation_manager, input_space)
        self.target_port = target_port
        self.target_curve = target_curve 
        self.loss_type = loss_type
        self.name = f"CurveMatching({target_port.name})"

    def compute_loss(self, fields, **kwargs):
        simulated = self.get_port_flux(fields, self.target_port) 
        
        diff = simulated - self.target_curve
        
        if self.loss_type == 'mse':
            loss = jnp.mean(diff**2, axis=tuple(range(1, diff.ndim)))
        elif self.loss_type == 'mae':
            loss = jnp.mean(jnp.abs(diff), axis=tuple(range(1, diff.ndim)))
            
        return loss

class WeightedSumObjective(DesignObjective):
    def __init__(self, objectives, weights):
        self.objectives = objectives
        self.weights = weights
        self.name = "WeightedSum"

    def compute_loss(self, fields, **kwargs):
        total_loss = 0.0
        individual_losses = {}
        
        for obj, w in zip(self.objectives, self.weights):
            loss = obj.compute_loss(fields, **kwargs)
            total_loss += w * loss
            
            # Store individual loss if we want to retrieve it later
            # But compute_loss returns a scalar/array.
            # We can't easily return a dict from compute_loss because JAX expects array.
            # We will handle the breakdown in OptimizationManager using a wrapper or aux output.
            
        return total_loss
    
    def compute_loss_detailed(self, fields, **kwargs):
        """
        Returns total_loss and a dictionary of individual losses.
        Used for reporting.
        """
        total_loss = 0.0
        details = {}
        
        for obj, w in zip(self.objectives, self.weights):
            loss = obj.compute_loss(fields, **kwargs)
            weighted_loss = w * loss
            total_loss += weighted_loss
            # Only store the raw loss in details to avoid clutter
            details[obj.name] = loss
            
        return total_loss, details

    def visualize(self, fields, design_idx=0, ax=None):
        # Create separate figures for each objective if ax is None
        # If ax is provided, we try to plot everything on it (which might be messy but it is what it is)
        
        for i, obj in enumerate(self.objectives):
            print(f"Visualizing component {i+1}/{len(self.objectives)}: {obj.name}")
            obj.visualize(fields, design_idx, ax=ax)

class NonVacuumObjective(BaseAnalysisObjective):
    def __init__(self, simulation_manager, input_space, target_port, threshold=100, steepness=10.0):
        """
        Penalizes currents below a threshold using a Softplus-like form.
        Essentially demands that the device is "ON" (non-vacuum behavior) across the entire input space.
        
        Loss increases linearly as current drops below threshold.
        Loss is ~0 if current > threshold.
        
        Args:
            threshold: The current value below which penalization starts.
            steepness: Controls how sharp the transition is.
        """
        super().__init__(simulation_manager, input_space)
        self.target_port = target_port
        self.threshold = threshold
        self.steepness = steepness
        self.name = f"NonVacuum({target_port.name})"

    def compute_loss(self, fields, **kwargs):
        # 1. Get Flux Grid (k, N1, N2...)
        flux_grid = jnp.abs(self.get_port_flux(fields, self.target_port))
        
        # 2. Compute Penalization
        # We want P(I) such that:
        # If I > threshold, P(I) ~ 0
        # If I < threshold, P(I) increases (linearly or softly)
        
        # Using Softplus on (threshold - I)
        # softplus(x) = log(1 + exp(x)) ~ max(0, x)
        # We scale it with steepness for sharper turn-on
        
        # delta = threshold - I
        # loss = softplus(steepness * delta) / steepness
        # This gives linear slope 1 for large delta (I << threshold)

        # 3. Average over input space (all dimensions except batch dim 0)
        delta = jnp.sum(jnp.mean((self.threshold - flux_grid), axis=tuple(range(1, flux_grid.ndim))))
        loss = jax.nn.softplus(self.steepness * delta) / self.steepness
        
        return loss

    def visualize(self, fields, design_idx=0, ax=None):
        flux_grid = jnp.abs(self.get_port_flux(fields, self.target_port)[design_idx])
        
        ndim = flux_grid.ndim
        
        created_fig = False
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 6))
            created_fig = True
        
        if ndim == 2:
            # Heatmap for 2D Input Space
            param1 = self.input_space.parameters[0]
            param2 = self.input_space.parameters[1]
            
            X, Y = np.meshgrid(param1.values, param2.values, indexing='ij')
            
            # Plot the Flux
            # Using shading='nearest' or 'auto' for clearer pixels
            c = ax.pcolormesh(X, Y, flux_grid, cmap='inferno', shading='auto') 
            
            # Add Colorbar
            # We use the figure from the axis if available, or plt
            fig = ax.get_figure()
            cbar = fig.colorbar(c, ax=ax, orientation='vertical', pad=0.02)
            cbar.set_label(f"Flux |{self.target_port.name}| (W/m)")
            
            # Contour line for threshold
            # We add a specific line for the threshold
            # If min flux > threshold, contour might warn. We check range.
            if jnp.min(flux_grid) < self.threshold < jnp.max(flux_grid):
                cs = ax.contour(X, Y, flux_grid, levels=[self.threshold], colors='cyan', linewidths=2.5, linestyles='--')
                # Label the contour
                ax.clabel(cs, inline=True, fontsize=10, fmt=f'Min={self.threshold}')
                
                # Add legend entry for the threshold
                from matplotlib.lines import Line2D
                custom_lines = [Line2D([0], [0], color='cyan', lw=2.5, linestyle='--')]
                ax.legend(custom_lines, [f'Threshold ({self.threshold})'], loc='upper right')
            else:
                # If threshold is not in range, we can't draw a contour.
                # But we should indicate if we are fully above or below.
                status = "PASS" if jnp.min(flux_grid) > self.threshold else "FAIL"
                color = "green" if status == "PASS" else "red"
                ax.text(0.05, 0.95, f"Status: {status}\n(All > {self.threshold})" if status == "PASS" else f"Status: {status}\n(All < {self.threshold})", 
                        transform=ax.transAxes, color=color, fontweight='bold',
                        bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

            ax.set_xlabel(param1.name)
            ax.set_ylabel(param2.name)
            ax.set_title(f"{self.name}\nFlux Heatmap vs Threshold")
            
        elif ndim == 1:
            # 1D Line Plot
            param1 = self.input_space.parameters[0]
            
            ax.plot(param1.values, flux_grid, label=f"{self.name} | Flux", linewidth=2)
            ax.axhline(self.threshold, color='red', linestyle='--', label=f"{self.name} Threshold")
            
            # Highlight violation regions
            violation = flux_grid < self.threshold
            if np.any(violation):
                ax.fill_between(param1.values, 0, self.threshold, where=violation, color='red', alpha=0.2)
                
            ax.set_xlabel(param1.name)
            ax.set_ylabel("Flux (W/m)")
            # ax.set_title(f"NonVacuum Check: {self.name}")
            ax.legend()
            ax.grid(True)
            
        else:
            # Histogram for higher dimensions
            ax.hist(flux_grid.flatten(), bins=30, alpha=0.7, color='blue', label=f"{self.name} Flux")
            ax.axvline(self.threshold, color='red', linestyle='--', linewidth=2, label="Threshold")
            ax.set_xlabel("Flux Magnitude")
            ax.set_ylabel("Count")
            # ax.set_title(f"NonVacuum Check: {self.name} (Histogram)")
            ax.legend()
            
        if created_fig:
            plt.show()
