from dataclasses import dataclass
from typing import Tuple, Dict, Any

@dataclass(frozen=True)
class SimulationConfig:
    dim: int
    N_particles: int
    N_mesh: Tuple[int, ...]
    t1: float
    dt: float
    boxsize: Tuple[float, ...]
    n0: float
    vb: float
    vth: float

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SimulationConfig":
        return cls(
            dim=int(d["dim"]),
            N_particles=int(d["N_particles"]),
            N_mesh=tuple(int(x) for x in d["N_mesh"]),
            t1=float(d["t1"]),
            dt=float(d["dt"]),
            boxsize=tuple(float(x) for x in d["boxsize"]),
            n0=float(d["n0"]),
            vb=float(d["vb"]),
            vth=float(d["vth"]),
        )

@dataclass(frozen=True)
class ConfigSet:
    configs: Dict[str, SimulationConfig]

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ConfigSet":
        return cls(
            configs={
                name: SimulationConfig.from_dict(cfg)
                for name, cfg in d.items()
            }
        )

    def __getitem__(self, key: str) -> SimulationConfig:
        return self.configs[key]