import jax
import jax.numpy as jnp
from abc import ABC, abstractmethod
from .materials import TunableMaterial

class TopologyDesign(ABC):
    def __init__(self, projection_filter=None):
        self.projection_filter = projection_filter

    @abstractmethod
    def get_kappa_map(self, design_vars, beta=None):
        """
        Returns a kappa_map function compatible with matinverse.Fourier.
        
        Args:
            design_vars: Dictionary containing 'rhos' (densities) and material params.
            beta: Projection parameter. If provided, 'rhos' will be projected inside this method.
        """
        pass
    
    @abstractmethod
    def get_num_density_fields(self):
        """
        Returns the number of density fields required (e.g. 1 for TwoPhase, 2 for ThreePhase).
        """
        return 1

    def project_design(self, rhos, beta):
        """
        Applies the projection filter to the densities.
        
        Args:
            rhos: Raw densities (optimization variables).
            beta: Projection strength/slope.
        
        Returns:
            Projected densities.
        """
        if self.projection_filter is None:
            return rhos
            
        if beta is None:
             # If no beta provided but filter exists, maybe return raw or raise warning?
             # Assuming beta is required for projection.
             return rhos

        # Apply filter element-wise or map over batch
        # We assume rhos is (k, C, Nx, Ny)
        # The filter typically expects (Nx, Ny) or (C, Nx, Ny) depending on definition.
        # Let's assume filter is for single channel (Nx, Ny) usually.
        
        project_fn = lambda x: self.projection_filter(x, beta)
        
        if rhos.ndim == 4: # (k, C, Nx, Ny)
             # vmap over k
             def project_multi_channel(channels):
                 return jax.vmap(project_fn)(channels)
             return jax.vmap(project_multi_channel)(rhos)
        else:
             # Fallback
             return rhos

    def get_initial_parameters(self, k_designs, Nx, Ny):
        """
        Returns the initial parameters for the optimization AND bounds.
        Returns:
            initial_params: Dictionary with 'rhos' (densities) and potentially other keys.
            lower_bounds: Dictionary with same structure.
            upper_bounds: Dictionary with same structure.
        """
        # Default implementation for density-only topology
        num_fields = self.get_num_density_fields()
        
        shape = (k_designs, num_fields, Nx, Ny)
            
        # Initialize with random 0 to 1
        key = jax.random.PRNGKey(42)
        # rhos key standardized
        rhos = jax.random.uniform(key, shape, minval=0.0, maxval=1.0)
        
        params = {'rhos': rhos}
        lb = {'rhos': jnp.zeros(shape)}
        ub = {'rhos': jnp.ones(shape)}
        
        return params, lb, ub

class TwoPhaseTopology(TopologyDesign):
    def __init__(self, material1, material2, projection_filter=None):
        super().__init__(projection_filter)
        self.mat1 = material1
        self.mat2 = material2
        
    def get_initial_parameters(self, k_designs, Nx, Ny):
        # 1. Get density vars
        key = jax.random.PRNGKey(42)
        # Use 'rhos' key with shape (k, 1, Nx, Ny)
        rhos = jax.random.uniform(key, (k_designs, 1, Nx, Ny), minval=0.0, maxval=1.0)
        
        init_params = {'rhos': rhos}
        lower_bounds = {'rhos': jnp.zeros((k_designs, 1, Nx, Ny))}
        upper_bounds = {'rhos': jnp.ones((k_designs, 1, Nx, Ny))}
        
        # Helper to pack params into array
        def pack_params(mat, prefix):
            p_dict = {}
            lb_dict = {}
            ub_dict = {}
            
            if isinstance(mat, TunableMaterial):
                p = mat.get_optimizable_parameters() # {name: val}
                b = mat.get_parameter_bounds()       # {name: (min, max)}
                
                # Ensure order consistency
                names = list(p.keys())
                values = [p[n] for n in names]
                mins = [b[n][0] for n in names]
                maxs = [b[n][1] for n in names]
                
                # Tile
                val_arr = jnp.tile(jnp.array(values), (k_designs, 1))
                min_arr = jnp.tile(jnp.array(mins), (k_designs, 1))
                max_arr = jnp.tile(jnp.array(maxs), (k_designs, 1))
                
                key = f'{prefix}_params'
                p_dict[key] = val_arr
                lb_dict[key] = min_arr
                ub_dict[key] = max_arr
                
            return p_dict, lb_dict, ub_dict
            
        p1, lb1, ub1 = pack_params(self.mat1, 'mat1')
        p2, lb2, ub2 = pack_params(self.mat2, 'mat2')
        
        init_params.update(p1)
        init_params.update(p2)
        
        lower_bounds.update(lb1)
        lower_bounds.update(lb2)
        
        upper_bounds.update(ub1)
        upper_bounds.update(ub2)
        
        return init_params, lower_bounds, upper_bounds

    def get_kappa_map(self, design_vars, beta=None):
        """
        design_vars: Dictionary containing 'rhos' and 'matX_params'.
        """
        # Standardized on 'rhos'
        raw_rhos = design_vars.get('rhos')
        rhos = self.project_design(raw_rhos, beta)
            
        # Pre-fetch param arrays if they exist
        mat1_params = design_vars.get('mat1_params')
        mat2_params = design_vars.get('mat2_params')
        
        # Bind methods
        kappa1_fn = self.mat1.get_conductivity
        kappa2_fn = self.mat2.get_conductivity

        # The Closure
        def kappa_map(b, s, T, t):
            # b[0] is design index
            idx = b[0]
            
            # Get params for this design
            p1 = mat1_params[idx] if mat1_params is not None else None
            p2 = mat2_params[idx] if mat2_params is not None else None
            
            k1 = kappa1_fn(T, p1)
            k2 = kappa2_fn(T, p2)
            
            # rhos is (k, 1, Nx, Ny).
            # Indexing: rhos[idx, 0] -> (Nx, Ny)
            # We need (Nx, Ny, 1, 1) for broadcasting against k1 (2,2)
            
            r = rhos[idx, 0, :, :, None, None]
            
            val = (r * k1 + (1.0 - r) * k2)[tuple(s)]
            return val
            
        return kappa_map

    def get_num_density_fields(self):
        return 1

class ThreePhaseTopology(TopologyDesign):
    def __init__(self, material1, material2, material3, projection_filter=None):
        super().__init__(projection_filter)
        self.mat1 = material1
        self.mat2 = material2
        self.mat3 = material3
        
    def get_initial_parameters(self, k_designs, Nx, Ny):
        # Three phase needs 2 density fields. 
        # We can pack them into a single 'rhos' array of shape (k, 2, Nx, Ny)
        # OR keep them separate? 
        # Request says: "All design parameters must consistently use 'rhos'"
        # So we should pack them.
        
        shape = (k_designs, 2, Nx, Ny)
        key = jax.random.PRNGKey(42)
        rhos = jax.random.uniform(key, shape, minval=0.0, maxval=1.0)
        
        init_params = {'rhos': rhos}
        lower_bounds = {'rhos': jnp.zeros(shape)}
        upper_bounds = {'rhos': jnp.ones(shape)}
        
        # Helper to pack params into array
        def pack_params(mat, prefix):
            p_dict = {}
            lb_dict = {}
            ub_dict = {}
            
            if isinstance(mat, TunableMaterial):
                p = mat.get_optimizable_parameters()
                b = mat.get_parameter_bounds()
                
                names = list(p.keys())
                values = [p[n] for n in names]
                mins = [b[n][0] for n in names]
                maxs = [b[n][1] for n in names]
                
                val_arr = jnp.tile(jnp.array(values), (k_designs, 1))
                min_arr = jnp.tile(jnp.array(mins), (k_designs, 1))
                max_arr = jnp.tile(jnp.array(maxs), (k_designs, 1))
                
                key = f'{prefix}_params'
                p_dict[key] = val_arr
                lb_dict[key] = min_arr
                ub_dict[key] = max_arr
                
            return p_dict, lb_dict, ub_dict
        
        for mat, prefix in [(self.mat1, 'mat1'), (self.mat2, 'mat2'), (self.mat3, 'mat3')]:
            p, lb, ub = pack_params(mat, prefix)
            init_params.update(p)
            lower_bounds.update(lb)
            upper_bounds.update(ub)
        
        return init_params, lower_bounds, upper_bounds
        
    def get_kappa_map(self, design_vars, beta=None):
        raw_rhos = design_vars.get('rhos')
        if raw_rhos is None:
             # Fallback logic for legacy keys not implemented for 3-phase to encourage 'rhos'
             raise ValueError("ThreePhaseTopology requires 'rhos' in design_vars")
             
        if beta is not None and self.projection_filter is not None:
            rhos = self.project_design(raw_rhos, beta)
        else:
            rhos = raw_rhos
            
        # Unpack rhos (k, 2, Nx, Ny)
        # rhos1 = rhos[:, 0]
        # rhos2 = rhos[:, 1]
        
        mat1_params = design_vars.get('mat1_params')
        mat2_params = design_vars.get('mat2_params')
        mat3_params = design_vars.get('mat3_params')
        
        kappa1_fn = self.mat1.get_conductivity
        kappa2_fn = self.mat2.get_conductivity
        kappa3_fn = self.mat3.get_conductivity
        
        def kappa_map(b, s, T, t):
            idx = b[0]
            
            p1 = mat1_params[idx] if mat1_params is not None else None
            p2 = mat2_params[idx] if mat2_params is not None else None
            p3 = mat3_params[idx] if mat3_params is not None else None
            
            k1 = kappa1_fn(T, p1)
            k2 = kappa2_fn(T, p2)
            k3 = kappa3_fn(T, p3)
            
            # rhos is (k, 2, Nx, Ny)
            r1 = rhos[idx, 0, :, :, None, None]
            r2 = rhos[idx, 1, :, :, None, None]
            
            mix = (r1 * k1 + (1.0 - r1) * k2) * r2 + (1.0 - r2) * k3
            
            return mix[tuple(s)]
            
        return kappa_map

    def get_num_density_fields(self):
        return 2
