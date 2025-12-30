from dataclasses import dataclass
from typing import Union, Optional, Any, List

@dataclass
class PortRegion:
    side: str # 'left', 'right', 'top', 'bottom'
    center: float # Absolute position
    width: float # Width in physical units

@dataclass
class Port:
    name: str
    regions: List[PortRegion] # A port can have multiple physical regions (e.g. split gate)
    value: Union[float, 'InputParameter'] 
    
    # Optional: Cache for region function
    _region_fn: Optional[Any] = None 
    
    def __hash__(self):
        return hash(self.name)
