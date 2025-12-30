from .materials import (
    Material, 
    LinearMaterial, 
    Vacuum, 
    Silicon, 
    GenericSigmoidSwitch,
    VanadiumDioxide,
    SiliconCarbide,
    AmorphousSilica,
    Polyethylene,
    TriggerMaterial,
    LimiterMaterial
)
from .topology import TopologyDesign, TwoPhaseTopology, ThreePhaseTopology
from .design_objectives import (
    CurveMatching, 
    WeightedSumObjective,
    SaturationObjective,
    GainObjective,
    PowerRatioObjective,
    NonVacuumObjective
)
from .simulation import SimulationManager
from .optimization_manager import OptimizationManager
from .ports import Port, PortRegion
from .inputs import InputParameter, InputSpace
from .visualization import VisualizationManager
