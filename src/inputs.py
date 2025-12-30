import jax.numpy as jnp
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Tuple

@dataclass
class InputParameter:
    name: str
    values: jnp.ndarray
    
    def __len__(self):
        return len(self.values)

class InputSpace:
    def __init__(self, parameters: List[InputParameter]):
        self.parameters = parameters
        self.param_map = {p.name: p for p in parameters}
        
        # Create meshgrid of inputs
        # If we have P1 (N1), P2 (N2), we want total N1*N2 simulations.
        # We need to broadcast them correctly.
        
        arrays = [p.values for p in parameters]
        if len(arrays) > 0:
            grids = jnp.meshgrid(*arrays, indexing='ij')
            # Flatten grids to (Total_Sims,)
            self.flat_values = {p.name: g.flatten() for p, g in zip(parameters, grids)}
            self.total_sims = self.flat_values[parameters[0].name].shape[0]
            self.grid_shape = tuple(len(p) for p in parameters)
        else:
            self.flat_values = {}
            self.total_sims = 1
            self.grid_shape = (1,)

    def get_values_for_port(self, port_value_obj) -> jnp.ndarray:
        """
        Returns the flat array of values for a given port definition.
        port_value_obj: Can be a float (fixed) or InputParameter (varying).
        """
        if isinstance(port_value_obj, InputParameter):
            if port_value_obj.name in self.flat_values:
                return self.flat_values[port_value_obj.name]
            else:
                # Should not happen if constructed correctly
                raise ValueError(f"Input parameter {port_value_obj.name} not in InputSpace")
        else:
            # Fixed value
            return jnp.full((self.total_sims,), port_value_obj)

    def get_batch_dims(self, k_designs: int) -> Tuple[int, int]:
        """
        Returns (k_designs, total_sims) for matinverse batch_map.
        """
        return (k_designs, self.total_sims)
        
    def get_axis_index(self, param_name: str) -> int:
        """
        Returns the axis index in the reshaped grid for a given parameter.
        """
        for i, p in enumerate(self.parameters):
            if p.name == param_name:
                return i
        raise ValueError(f"Parameter {param_name} not found in InputSpace")
