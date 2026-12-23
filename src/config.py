"""Configuration loader for the IoT Hybrid Trust Simulation.

Loads YAML configuration files for the three-tier parameter hierarchy:
- Tier 1: Deployment parameters (deployment_config.yaml, deployment_presets.yaml)
- Tier 2: Research parameters (research_parameters.yaml)
- Tier 3: Fixed model parameters (model_parameters.yaml, evidence_defaults.yaml)
"""

import os
import logging
from pathlib import Path

try:
    import yaml
except ImportError:
    yaml = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('simulation_config')


def _load_yaml_file(filename: str, base_dir: Path = None) -> dict:
    """Load a YAML file from the specified directory."""
    if yaml is None:
        raise RuntimeError(
            f"PyYAML is required to load configuration '{filename}'. "
            f"Install it via requirements.txt."
        )
    if base_dir is None:
        base_dir = Path(__file__).parent / "conf" / "manuscript3"
    path = base_dir / filename
    if not path.exists():
        raise FileNotFoundError(f"Required configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration in '{filename}' must be a YAML mapping.")
    return data


def load_deployment_config(profile: str = "balanced", preset: str = None, base_dir: Path = None) -> dict:
    """Load Tier 1 (deployment) parameters."""
    if base_dir is None:
        base_dir = Path(__file__).parent / "conf" / "manuscript3"
    
    # 1) Preset from YAML (preferred)
    if preset:
        presets_yaml = _load_yaml_file("deployment_presets.yaml", base_dir)
        if isinstance(presets_yaml, dict):
            presets = presets_yaml.get("presets", {})
            if preset in presets:
                return presets[preset].get("parameters", {})

    # 2) Profile from YAML deployment_config.yaml (Tier 1)
    deployment_yaml = _load_yaml_file("deployment_config.yaml", base_dir)
    params = deployment_yaml.get("parameters")
    if not isinstance(params, dict):
        raise ValueError("deployment_config.yaml must contain a top-level 'parameters' mapping.")
    return params


def get_scenario_override(scenario_name: str, base_dir: Path = None) -> dict:
    """Get scenario-specific Tier 1 overrides."""
    if base_dir is None:
        base_dir = Path(__file__).parent / "conf" / "manuscript3"
    deployment_yaml = _load_yaml_file("deployment_config.yaml", base_dir)
    overrides = deployment_yaml.get("scenario_overrides", {})
    if not isinstance(overrides, dict):
        return {}
    return overrides.get(scenario_name, {})


class EvidenceDefaults:
    """Resolves missing evidence fields from evidence_defaults.yaml.

    Replaces the previous pattern of record.get(key, hardcoded_default),
    which made a missing measurement indistinguishable from a real one.

    Guarantees
    ----------
    * Every lookup is explicit about the section and key it wants.
    * A missing key raises KeyError — the YAML is the contract.
    * Every actual substitution is logged and counted.
    * on_missing: raise turns all substitutions into hard failures.
    """

    _VALID_POLICIES = ("warn", "raise", "neutral")

    def __init__(self, base_dir: Path = None):
        if base_dir is None:
            base_dir = Path(__file__).parent / "conf" / "manuscript3"
        raw = _load_yaml_file("evidence_defaults.yaml", base_dir)

        policy = raw.get("on_missing", "warn")
        if policy not in self._VALID_POLICIES:
            raise ValueError(
                f"evidence_defaults.yaml: 'on_missing' must be one of "
                f"{self._VALID_POLICIES}, got {policy!r}"
            )
        self.on_missing = policy
        self.track_counts = bool(raw.get("track_counts", True))
        self.substitution_confidence = float(raw.get("substitution_confidence", 0.3))
        if not (0.0 <= self.substitution_confidence <= 1.0):
            raise ValueError(
                "evidence_defaults.yaml: 'substitution_confidence' must be in "
                f"[0, 1], got {self.substitution_confidence}"
            )

        self._sections = {
            name: value
            for name, value in raw.items()
            if isinstance(value, dict)
        }
        if not self._sections:
            raise ValueError(
                "evidence_defaults.yaml contains no default sections; expected "
                "at least one of: " + ", ".join(self._known_sections())
            )

        self._missing_counts: dict[tuple[str, str], int] = {}
        self._resolution_counts: dict[tuple[str, str], int] = {}
        logger.info(
            "EvidenceDefaults loaded: %d sections, on_missing=%s",
            len(self._sections),
            self.on_missing,
        )

    @staticmethod
    def _known_sections() -> tuple[str, ...]:
        return (
            "device",
            "component",
            "interaction",
            "trust_baseline",
            "metrics",
            "malfunction",
        )

    def get(self, section: str, key: str):
        """Return the configured default for section/key."""
        try:
            section_map = self._sections[section]
        except KeyError:
            raise KeyError(
                f"evidence_defaults.yaml has no section {section!r}. "
                f"Available sections: {sorted(self._sections)}"
            ) from None
        try:
            return section_map[key]
        except KeyError:
            raise KeyError(
                f"evidence_defaults.yaml section {section!r} has no key {key!r}. "
                f"Available keys: {sorted(section_map)}"
            ) from None

    def resolve(self, section: str, key: str, record, *, context: str = ""):
        """Return record[key] if present, else the configured default."""
        if isinstance(record, dict) and key in record and record[key] is not None:
            return record[key]

        value = self.get(section, key)
        where = f"{section}.{key}"
        if context:
            where = f"{where} ({context})"

        if self.on_missing == "raise":
            raise KeyError(
                f"Missing required evidence {where!r} and on_missing='raise'."
            )

        if self.track_counts:
            k = (section, key)
            self._missing_counts[k] = self._missing_counts.get(k, 0) + 1

        if self.on_missing == "warn":
            logger.warning(
                "Evidence default used for %s -> %r (substituted, not measured)",
                where,
                value,
            )
        return value

    def resolve_checked(self, section: str, key: str, record, *, context: str = ""):
        """Like resolve but also reports provenance confidence.

        Returns (value, confidence) where confidence is 1.0 when the field was present
        in the record and substitution_confidence when it was defaulted.
        """
        present = (
            isinstance(record, dict)
            and key in record
            and record[key] is not None
        )
        if self.track_counts:
            k = (section, key)
            self._resolution_counts[k] = self._resolution_counts.get(k, 0) + 1
        value = self.resolve(section, key, record, context=context)
        confidence = 1.0 if present else self.substitution_confidence
        return value, confidence

    def get_missing_counts(self) -> dict[str, int]:
        """Return {"section.key": count} for every substituted field."""
        return {f"{s}.{k}": n for (s, k), n in sorted(self._missing_counts.items())}

    def get_resolution_counts(self) -> dict[str, int]:
        """{"section.key": n} for every resolve_checked call."""
        return {f"{s}.{k}": n for (s, k), n in sorted(self._resolution_counts.items())}

    def provenance_for(self, field: str) -> str:
        """Classify one section.key as measured / substituted / unused."""
        key = tuple(field.split(".", 1))
        if len(key) != 2:
            return "unknown"
        resolved = self._resolution_counts.get(key, 0)
        substituted = self._missing_counts.get(key, 0)
        if resolved == 0:
            return "unused"
        if substituted == 0:
            return "measured"
        if substituted >= resolved:
            return "substituted"
        return "mixed"

    def total_missing(self) -> int:
        return sum(self._missing_counts.values())

    def report(self) -> str:
        """Human-readable audit of every substitution made so far."""
        if not self._missing_counts:
            return "EvidenceDefaults: no substitutions (all evidence measured)."
        rows = sorted(self._missing_counts.items(), key=lambda kv: -kv[1])
        lines = [
            f"EvidenceDefaults: {self.total_missing()} substitutions "
            f"across {len(rows)} field(s):"
        ]
        lines += [f"  {s}.{k}: {n}" for (s, k), n in rows]
        return "\n".join(lines)


def load_evidence_defaults(base_dir: Path = None) -> EvidenceDefaults:
    """Load the Tier-3 evidence defaults."""
    return EvidenceDefaults(base_dir)


class SimulationConfig:
    """Centralized configuration for the IoT Hybrid Trust Simulation."""

    def __init__(self, deployment_profile: str = 'balanced', preset: str = None, 
                 optimization_mode: str = None, manuscript_filter: str = None):
        """
        Initialize configuration.
        
        Args:
            deployment_profile: Tier 1 parameter profile name
            preset: Optional preset name to override profile
            optimization_mode: 'ultra_quick', 'quick', 'realistic', or None (full)
            manuscript_filter: Filter for manuscript-specific configs (e.g., 'm3')
        """
        self.deployment_profile = deployment_profile
        self.preset = preset
        self.optimization_mode = optimization_mode
        self.manuscript_filter = manuscript_filter

        # Load YAML configurations from src/conf/manuscript3
        conf_dir = Path(__file__).parent / "conf" / "manuscript3"
        self.deployment_params = load_deployment_config(deployment_profile, preset, conf_dir)
        self.research_cfg = _load_yaml_file("research_parameters.yaml", conf_dir)
        self.model_cfg = _load_yaml_file("model_parameters.yaml", conf_dir)
        
        # Tier 3: evidence defaults (single source of truth for missing fields)
        self.evidence_defaults = load_evidence_defaults(conf_dir)

        # Simulation mode
        sim_modes = self.model_cfg.get("simulation_modes", {})
        mode_key = optimization_mode if optimization_mode in sim_modes else "full"
        if mode_key not in sim_modes:
            raise KeyError(f"'simulation_modes.{mode_key}' not found in model_parameters.yaml")
        settings = sim_modes[mode_key]

        mode_display = mode_key.upper().replace("_", " ")
        logger.info("%s MODE CONFIGURATION LOADED", mode_display)

        # General settings
        self.num_devices = settings["num_devices"]
        self.num_time_steps = settings["num_time_steps"]
        self.adversary_ratio = self.deployment_params.get("adversary_ratio", settings.get("adversary_ratio", 0.15))

        # Quick mode flag
        self.quick_mode = optimization_mode in ["quick", "ultra_quick", "realistic"]

        # Infrastructure settings
        self.num_mec_servers = settings["num_mec_servers"]
        self.num_cloud_servers = settings["num_cloud_servers"]
        self.num_wan_networks = settings["num_wan_networks"]

        # Radio/WAN node calculation
        infra_topo = self.model_cfg.get("infrastructure_topology", {})
        self.radio_divisor = infra_topo.get("radio_nodes", {}).get("divisor", 20)
        self.radio_minimum = infra_topo.get("radio_nodes", {}).get("minimum", 5)
        self.wan_divisor = infra_topo.get("wan_nodes", {}).get("divisor", 50)
        self.wan_minimum = infra_topo.get("wan_nodes", {}).get("minimum", 2)

        # Trust computation parameters
        self.trust_threshold = self.deployment_params.get("trust_threshold")
        self.horizontal_weight = self.deployment_params.get("horizontal_weight", 0.767)
        self.vertical_weight = self.deployment_params.get("vertical_weight", 0.233)

        # Attack simulation parameters
        attack_period = self.research_cfg.get("attack_period", {})
        self.attack_start_percentage = attack_period.get("start_percentage", 0.20)
        self.attack_end_percentage = attack_period.get("end_percentage", 0.80)

        # Malfunctioning device settings
        self.malfunctioning_cfg = self.research_cfg.get("malfunctioning_devices", {})
        self.malfunctioning_ratio = self.malfunctioning_cfg.get("malfunctioning_ratio", 0.10)

        # Expose malfunctioning config for scenario access
        self.malfunctioning_device_config = self.malfunctioning_cfg

        # Joint fusion config
        self.joint_fusion_cfg = self.model_cfg.get("joint_fusion", {})

        # Service mix
        self.service_mix = self.model_cfg.get("service_mix", {
            "periodic_monitoring": 0.4,
            "edge_analytics": 0.4,
            "cloud_coordinated_control": 0.2
        })

        # Copula configuration
        self.copula_config = self.get_copula_config()

        # Behaviour scoring
        self.behaviour_scoring = self.model_cfg.get("behaviour_scoring", {})

        # Vertical trust dynamics
        self.vertical_trust = self.model_cfg.get("vertical_trust", {})

        logger.info(f"Configuration: {self.num_devices} devices, {self.num_time_steps} time steps")
        logger.info(f"Deployment profile: {deployment_profile}")

    def get_copula_config(self) -> dict:
        """Returns comprehensive copula-based data synthesis configuration."""
        cfg = self.model_cfg.get("copula_config", {}).copy()
        cfg["copula_sample_size"] = self.num_devices
        return cfg

    def get_model_params(self) -> dict:
        """Tier 3: Fixed model parameters."""
        return {
            'copula_config': self.copula_config,
            'infrastructure_topology': self.model_cfg.get("infrastructure_topology", {}),
            'service_mix': self.service_mix,
            'behaviour_scoring': self.behaviour_scoring,
            'vertical_trust': self.vertical_trust,
            'joint_fusion': self.joint_fusion_cfg,
        }

    def get_deployment_params(self) -> dict:
        """Tier 1: User-facing deployment parameters."""
        return self.deployment_params.copy()

    def get_research_params(self) -> dict:
        """Tier 2: Research/experimentation parameters."""
        return self.research_cfg.copy()

    def get_scenario_params(self, scenario_name: str) -> dict:
        """Get parameters with scenario-specific overrides."""
        base_params = self.deployment_params.copy()
        overrides = get_scenario_override(scenario_name, Path(__file__).parent / "conf" / "manuscript3")
        base_params.update(overrides)
        return base_params

    def get_vertical_trust_config(self) -> dict:
        """Get vertical trust configuration from model parameters."""
        return self.model_cfg.get("vertical_trust", {})

    def get_behaviour_scoring_config(self) -> dict:
        """Get behaviour scoring configuration from model parameters."""
        return self.model_cfg.get("behaviour_scoring", {})

    @property
    def joint_trust_scenario_config(self) -> dict:
        """Get joint trust scenario configuration from research parameters."""
        return self.research_cfg.get("joint_trust_scenario", {})

    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            'num_devices': self.num_devices,
            'num_time_steps': self.num_time_steps,
            'adversary_ratio': self.adversary_ratio,
            'malfunctioning_ratio': self.malfunctioning_ratio,
            'num_mec_servers': self.num_mec_servers,
            'num_cloud_servers': self.num_cloud_servers,
            'num_wan_networks': self.num_wan_networks,
            'trust_threshold': self.trust_threshold,
            'horizontal_weight': self.horizontal_weight,
            'vertical_weight': self.vertical_weight,
            'optimization_mode': self.optimization_mode,
            'manuscript_filter': self.manuscript_filter,
        }


# Convenience function for quick config creation
def create_config(**kwargs) -> SimulationConfig:
    """Create a SimulationConfig with default or custom settings."""
    return SimulationConfig(**kwargs)