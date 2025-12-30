import jax.numpy as jnp
from jax import nn
from abc import ABC, abstractmethod

class Material(ABC):
    @abstractmethod
    def get_conductivity(self, T, params=None):
        """
        Returns conductivity tensor (2x2) given Temperature T (scalar or array).
        Must be fully differentiable.
        params: Optional dictionary of parameters for optimization.
        """
        pass

class TunableMaterial(Material):
    """
    Interface for materials that have optimizable parameters.
    """
    @abstractmethod
    def get_optimizable_parameters(self):
        """
        Returns a dict of parameter definitions: {name: initial_value}
        """
        pass
    
    @abstractmethod
    def get_parameter_bounds(self):
        """
        Returns a dict of bounds for each parameter: {name: (min, max)}
        """
        pass

# ==========================================
# Base Helpers
# ==========================================

class IsotropicMaterial(Material):
    """Helper for materials where k_xx = k_yy = k(T)."""
    def get_conductivity(self, T, params=None):
        """Default implementation raises error if not overridden"""
        raise NotImplementedError("Subclasses should implement get_conductivity")
class LinearMaterial(IsotropicMaterial):
    def __init__(self, k=1.0):
        self.k = k
    
    def get_conductivity(self, T, params=None):
        return self.k * jnp.eye(2)
        

class Vacuum(LinearMaterial):
    def __init__(self, k=1e-3):
        # Vacuum is never truly 0 in FEM to avoid singular matrices.
        # 1e-3 is usually sufficient insulation for W/mK scales.
        super().__init__(k)

# ==========================================
# Crystalline Materials (k decreases with T)
# ==========================================

class Silicon(IsotropicMaterial):
    def __init__(self):
        """
        High-Fidelity Silicon model based on Glassbrenner & Slack / Touloukian.
        Valid range: ~300K to 1600K.
        
        Formula: k(T) = 1 / (A + B*T + C*T^2)
        This captures the phonon-phonon scattering saturation better than simple T^-n.
        """
        # Coefficients fitted to standard data for Bulk Si
        self.A = 0.03
        self.B = 1.56e-3
        self.C = 1.65e-6
        self.scaling = 100.0 # Adjusts magnitude to fit ~148 W/mK at 300K

    def get_conductivity(self, T, params=None):
        # Clamp T to prevent division by zero in numerical edge cases
        T_safe = jnp.maximum(T, 50.0)
        
        # Rational function is numerically more stable than power laws for optimization
        k = self.scaling / (self.A + self.B * T_safe + self.C * (T_safe**2))
        
        # Broadcast manually
        eye = jnp.eye(2)
        return k * eye

class SiliconCarbide(IsotropicMaterial):
    def __init__(self):
        """
        SiC model. Very high conductivity, drops sharply.
        Reference: Munro, 'Material Properties of a Sintered alpha-SiC'
        k ~ 1 / (T) behavior dominates.
        """
    def get_conductivity(self, T, params=None):
        T_safe = jnp.maximum(T, 100.0)
        # Empirical fit for SiC in W/mK
        # k(300K) ~ 490 W/mK, k(1000K) ~ 100 W/mK
        k = 52000.0 / (T_safe - 140.0)
        
        eye = jnp.eye(2)
        return k * eye

# ==========================================
# Amorphous Materials (k INCREASES with T)
# ==========================================

class AmorphousSilica(IsotropicMaterial):
    def __init__(self):
        """
        Amorphous SiO2 (Glass). 
        CRITICAL FOR TRANSISTORS: Conductivity INCREASES with Temperature.
        This provides the contrast needed for NDTR when paired with Silicon.
        Range: 300K - 1000K
        """
    def get_conductivity(self, T, params=None):
        # Linear approximation from standard data
        # k(300K) ~ 1.38, k(1000K) ~ 2.5
        # k = A + B*T
        k = 0.9 + 0.0016 * T
        eye = jnp.eye(2)
        return k * eye

class Polyethylene(IsotropicMaterial):
    def __init__(self):
        """
        HDPE Polymer.
        Very low conductivity, slight increase with T.
        Good for 'Insulator that leaks slightly more when hot'.
        """
    def get_conductivity(self, T, params=None):
        # k ~ 0.3 at 300K rising to 0.5 near melting (approx model)
        k = 0.3 + 5e-4 * (T - 273.15)
        eye = jnp.eye(2)
        return k * eye

# ==========================================
# Phase Change & Switching Materials
# ==========================================

class VanadiumDioxide(IsotropicMaterial):
    def __init__(self, T_transition=340.0, width=10.0, k_insulator=6.0, k_metal=0.5):
        """
        VO2 Phase Change Material.
        The "Magic" switching material.
        
        Args:
            T_transition: Critical temperature (MIT) ~ 340K / 67C
            width: Smoothness of the transition (smaller = sharper, harder to optimize)
            k_insulator: k in the cold state (actually HIGHER for thin film thermal VO2 often)
            k_metal: k in the hot state (lattice component drops, electronic rises, complex balance)
            
        Note on VO2 Thermal Conductivity:
        Unlike electrical conductivity (which jumps 1000x), thermal k often *drops* or changes slightly upon heating due to phonon changes, or increases if 
        electronic contribution dominates. 
        Adjust k_insulator/k_metal based on specific thin-film data.
        """
        self.Tc = T_transition
        self.width = width
        self.k_cold = k_insulator
        self.k_hot = k_metal

    def get_conductivity(self, T, params=None):
        # Differentiable Step Function (Sigmoid)
        # 0.0 (Cold) -> 1.0 (Hot)
        
        # Check if params override defaults
        Tc = params['Tc'] if params and 'Tc' in params else self.Tc
        width = params['width'] if params and 'width' in params else self.width
        k_cold = params['k_cold'] if params and 'k_cold' in params else self.k_cold
        k_hot = params['k_hot'] if params and 'k_hot' in params else self.k_hot
        
        phase = nn.sigmoid((T - Tc) / width)
        
        # Interpolate
        k = k_cold + (k_hot - k_cold) * phase
        
        eye = jnp.eye(2)
        return k * eye

class GenericSigmoidSwitch(IsotropicMaterial, TunableMaterial):
    """
    Useful for Inverse Design: Let the optimizer find the best parameters.
    """
    def __init__(self, T_c, k_low, k_high, sharpness=5.0):
        self.Tc = T_c
        self.k_low = k_low
        self.k_high = k_high
        self.sharpness = sharpness

    def get_conductivity(self, T, params=None):
        if params is not None:
            # Assume params is 1D array [Tc, k_low, k_high, sharpness]
            # or dictionary (legacy support)
            if hasattr(params, 'keys'):
                Tc = params.get('Tc', self.Tc)
                k_low = params.get('k_low', self.k_low)
                k_high = params.get('k_high', self.k_high)
                sharpness = params.get('sharpness', self.sharpness)
            else:
                # Array unpacking
                # params shape might be (4,)
                Tc = params[0]
                k_low = params[1]
                k_high = params[2]
                sharpness = params[3]
        else:
            Tc, k_low, k_high, sharpness = self.Tc, self.k_low, self.k_high, self.sharpness

        # Tanh is essentially a rescaled sigmoid, often numerically cleaner in JAX
        # Mapping tanh (-1 to 1) to (0 to 1)
        phase = 0.5 * (jnp.tanh((T - Tc) / sharpness) + 1.0)
        k = k_low + (k_high - k_low) * phase
        
        eye = jnp.eye(2)
        return k * eye
        
    def get_optimizable_parameters(self):
        # The order here defines the order in the params array
        return {
            'Tc': self.Tc,
            'k_low': self.k_low,
            'k_high': self.k_high,
            'sharpness': self.sharpness
        }

    def get_parameter_bounds(self):
        return {
            'Tc': (200.0, 500.0),
            'k_low': (0.1, 5.0),
            'k_high': (0.1, 5.0),
            'sharpness': (1.0, 50.0)
        }

class TriggerMaterial(IsotropicMaterial,TunableMaterial):
    """
    Material 1: The 'Switch'.
    Behaves like VO2 or a Phase Change Memory.
    - Low T: Insulator (Blocks heat)
    - High T: Conductor (Allows heat)
    - Transition: Sharp step at T_trigger
    """
    def __init__(self, T_trigger=340.0, width=5.0, k_off=0.2, k_on=10.0):
        self.T_trigger = T_trigger
        self.width = width
        self.k_off = k_off
        self.k_on = k_on

    def get_conductivity(self, T, params=None):
        # Extract params if provided, else use defaults
        if params is not None:
             if hasattr(params, 'get'):
                 Tc = params.get('T_trigger', self.T_trigger)
                 w = params.get('width', self.width)
                 k_min = params.get('k_off', self.k_off)
                 k_max = params.get('k_on', self.k_on)
             else:
                 # Array unpacking based on get_optimizable_parameters order:
                 # 'T_trigger', 'width', 'k_off', 'k_on'
                 Tc = params[0]
                 w = params[1]
                 k_min = params[2]
                 k_max = params[3]
        else:
             Tc = self.T_trigger
             w = self.width
             k_min = self.k_off
             k_max = self.k_on

        # Sigmoid Activation
        # 0.0 -> 1.0 transition
        activation = nn.sigmoid((T - Tc) / w)
        
        k = k_min + (k_max - k_min) * activation
        return k * jnp.eye(2)

    def get_optimizable_parameters(self):
        return {
            'T_trigger': self.T_trigger,
            'width': self.width,
            'k_off': self.k_off,
            'k_on': self.k_on
        }

    def get_parameter_bounds(self):
        return {
            'T_trigger': (300.0, 450.0), # Optimize the switching point
            'width': (1.0, 20.0),        # Optimize sharpness
            'k_off': (0.1, 1.0),
            'k_on': (5.0, 50.0)
        }


class LimiterMaterial(IsotropicMaterial,TunableMaterial):
    """
    Material 2: The 'Ballast'.
    Behaves like High-Purity Silicon or SiC.
    - Conductivity DROPS as T increases (Phonon scattering).
    - Formula: k(T) = A / (T - B)
    - This provides the 'Negative Feedback' needed for saturation.
    """
    def __init__(self, scale=30000.0, offset=0.0):
        # Default roughly mimics Silicon (k=150 at 300K -> 30000/200?) 
        # Actually Si is ~148 at 300K. Let's say k = 45000 / T
        self.scale = scale
        self.offset = offset # Singularity offset

    def get_conductivity(self, T, params=None):
        if params is not None:
             if hasattr(params, 'get'):
                 A = params.get('scale', self.scale)
                 B = params.get('offset', self.offset)
             else:
                 # Array unpacking: 'scale', 'offset'
                 A = params[0]
                 B = params[1]
        else:
             A = self.scale
             B = self.offset
        
        # Safe denominator to avoid division by zero
        # We assume operating range > 100K
        denom = jnp.maximum(T - B, 10.0) 
        
        k = A / denom
        
        return k * jnp.eye(2)

    def get_optimizable_parameters(self):
        return {'scale': self.scale, 'offset': self.offset}

    def get_parameter_bounds(self):
        # A large scale means a more conductive material that still decays
        return {
            'scale': (10000.0, 100000.0), 
            'offset': (-200.0, 200.0)
        }