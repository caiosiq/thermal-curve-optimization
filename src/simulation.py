import jax
import jax.numpy as jnp
try:
    from matinverse import BoundaryConditions, Fourier
except ImportError:
    pass
import numpy as np

class SimulationManager:
    def __init__(self, geo, topology_design, nodesx, nodesy, 
                 ports, input_space, k_designs, rad_loss=False):
        self.geo = geo
        self.topology = topology_design
        self.nodesx = nodesx
        self.nodesy = nodesy
        self._fix_geo_normals()
        
        # Internal configuration
        self.ports = ports
        self.input_space = input_space
        self.rad_loss = rad_loss
        self.k_designs = k_designs
        
        # Initialize BCS and Batch Dims if inputs are provided
        self.bcs = None
        self.batch_dims = None
        self._setup_simulation_environment()

    def _setup_simulation_environment(self):
        """Creates BCS and batch dimensions based on provided config."""
        self.bcs, _ = self.create_boundary_conditions(
            self.ports, self.input_space, rad_loss=self.rad_loss
        )
        self.batch_dims = self.input_space.get_batch_dims(self.k_designs)

    def _fix_geo_normals(self):
        # Robustly fix transposed normals if detected
        if hasattr(self.geo, 'normals'):
            # Expect (N, 2). If (2, N) where N > 2, transpose it.
            if self.geo.normals.shape[0] == 2 and self.geo.normals.shape[1] > 2:
                print(f"DEBUG: Fixing transposed normals in SimulationManager. Shape was {self.geo.normals.shape}")
                try:
                    import equinox as eqx
                    self.geo = eqx.tree_at(lambda g: g.normals, self.geo, self.geo.normals.T)
                except ImportError:
                    print("DEBUG: equinox not found, attempting direct assignment (may fail if immutable)")
                    try:
                        self.geo.normals = self.geo.normals.T
                    except Exception as e:
                        print(f"DEBUG: Direct assignment failed: {e}")
                except Exception as e:
                    print(f"DEBUG: Failed to fix normals with equinox: {e}")

    def _create_single_region_fn(self, region):
        side = region.side
        center_pos = region.center
        width = region.width
        
        nodesx = self.nodesx
        nodesy = self.nodesy
        
        if side == 'left':
            xnode = nodesx[0]
            dim_idx = 1
            node_axis = 0
            fixed_val = xnode
        elif side == 'right':
            xnode = nodesx[-1]
            dim_idx = 1
            node_axis = 0
            fixed_val = xnode
        elif side == 'bottom':
            ynode = nodesy[0]
            dim_idx = 0
            node_axis = 1
            fixed_val = ynode
        elif side == 'top':
            ynode = nodesy[-1]
            dim_idx = 0
            node_axis = 1
            fixed_val = ynode
        else:
            raise ValueError(f"Unknown side: {side}")

        def region_fn(p):
            on_boundary = jnp.isclose(p[node_axis], fixed_val)
            in_range = jnp.absolute(p[dim_idx] - center_pos) <= (width / 2.0)
            return on_boundary & in_range
            
        return region_fn

    def _create_region_fn(self, port):
        fns = [self._create_single_region_fn(r) for r in port.regions]
        
        def combined_region_fn(p):
            result = fns[0](p)
            for fn in fns[1:]:
                result = result | fn(p)
            return result
            
        return combined_region_fn

    def create_boundary_conditions(self, ports, input_space, rad_loss=False, sigma=5.67e-8, T_base=0):
        if rad_loss:
            def rad_flux(batch, x, t, dT):
                if dT is None:
                    return 0.0
                return sigma*((dT+T_base)**4-T_base**4)
                
            bcs = BoundaryConditions(self.geo, default_flux=rad_flux)
        else:
            bcs = BoundaryConditions(self.geo)
            
        input_indices = {}
        
        for port in ports:
            if port._region_fn is None:
                port._region_fn = self._create_region_fn(port)
            
            T_values = input_space.get_values_for_port(port.value)
            
            val_fn = lambda batch, x, t, T=T_values: T[batch[1]]
            
            inds = bcs.temperature(port._region_fn, val_fn)
            input_indices[port.name] = inds
            
        return bcs, input_indices

    def run_simulation(self, design_variable, beta=None):
        """
        Runs the simulation.
        
        Args:
            design_variable: Dictionary with 'rhos' and params.
            beta: Projection parameter passed to topology.get_kappa_map
        """
        # Use internal configuration if arguments are missing
        bcs = self.bcs
        batch_dims = self.batch_dims

        kappa_map = self.topology.get_kappa_map(design_variable, beta=beta)

        fields, scalar_outputs, stats = Fourier(self.geo, bcs, kappa_map, batch_map=batch_dims)
        
        return fields, scalar_outputs, stats

    def compute_port_flux(self, fields, port, batch_dims=None):
        if getattr(port, "_region_mask", None) is None:
            centroids = self.geo.boundary_centroids
            mask = port._region_fn(centroids.T) 
            
            flux_density = fields['Boundary_flux'] 
            areas = self.geo.boundary_areas        
            
            w = areas * mask.astype(flux_density.dtype)
            
            flux_vals = jnp.einsum("...s,s->...", flux_density, w)
            return flux_vals

        else:
             centroids = self.geo.boundary_centroids
             mask = port._region_fn(centroids.T)
             flux_density = fields['Boundary_flux']
             areas = self.geo.boundary_areas
             w = areas * mask.astype(flux_density.dtype)
             flux_vals = jnp.einsum("...s,s->...", flux_density, w)
             return flux_vals
