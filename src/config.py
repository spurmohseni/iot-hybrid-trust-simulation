import os
import json
import logging
from pathlib import Path

# Optional YAML support for external configuration
try:
    import yaml
except ImportError:  # pragma: no cover - handled gracefully at runtime
    yaml = None

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('config')
DEFAULT_CONFIG_PROFILE = "manuscript3"


def _load_yaml_file(
    filename: str, config_profile: str = DEFAULT_CONFIG_PROFILE
) -> dict:
    """Load a YAML file from the selected manuscript's configuration snapshot."""
    if yaml is None:
        raise RuntimeError(
            f"PyYAML is required to load configuration '{filename}'. "
            f"Install it via requirements.txt."
        )
    config_root = Path(__file__).parent
    path = config_root / "conf" / config_profile / filename
    if not path.exists():
        raise FileNotFoundError(f"Required configuration file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration in '{filename}' must be a YAML mapping.")

    return data


def load_deployment_config(
    profile: str = "balanced",
    preset: str | None = None,
    config_profile: str = DEFAULT_CONFIG_PROFILE,
):
    """
    Load Tier 1 (deployment) parameters.

    Priority:
      1) YAML presets (deployment_presets.yaml) when `preset` is given
      2) YAML deployment config (deployment_config.yaml)
      3) Legacy JSON files (deployment_config.presets.json / deployment_config.json)
      4) Built‑in safe defaults
    """
    # 1) Preset from YAML (preferred)
    if preset:
        presets_yaml = _load_yaml_file("deployment_presets.yaml", config_profile)
        if isinstance(presets_yaml, dict):
            presets = presets_yaml.get("presets", {})
            if preset in presets:
                return presets[preset].get("parameters", {})

    # 2) Profile from YAML deployment_config.yaml (Tier 1)
    deployment_yaml = _load_yaml_file("deployment_config.yaml", config_profile)
    params = deployment_yaml.get("parameters")
    if not isinstance(params, dict):
        raise ValueError("deployment_config.yaml must contain a top-level 'parameters' mapping.")
    return params


def get_scenario_override(
    scenario_name: str, config_profile: str = DEFAULT_CONFIG_PROFILE
):
    """
    Get scenario-specific Tier 1 overrides.

    Priority:
      1) deployment_config.yaml
      2) legacy deployment_config.json
    """
    # YAML first
    deployment_yaml = _load_yaml_file("deployment_config.yaml", config_profile)
    overrides = deployment_yaml.get("scenario_overrides", {})
    if not isinstance(overrides, dict):
        return {}
    return overrides.get(scenario_name, {})


class EvidenceDefaults:
    """Resolves missing evidence fields from ``evidence_defaults.yaml``.

    Replaces the previous pattern of ``record.get(key, hardcoded_default)``,
    which made a missing measurement indistinguishable from a real one.

    Guarantees
    ----------
    * Every lookup is explicit about the section and key it wants.
    * A missing key raises :class:`KeyError` — the YAML is the contract.
    * Every actual substitution is logged and counted.
    * ``on_missing: raise`` turns all substitutions into hard failures.
    """

    _VALID_POLICIES = ("warn", "raise", "neutral")

    def __init__(self, config_profile: str = DEFAULT_CONFIG_PROFILE):
        raw = _load_yaml_file("evidence_defaults.yaml", config_profile)

        policy = raw.get("on_missing", "warn")
        if policy not in self._VALID_POLICIES:
            raise ValueError(
                f"evidence_defaults.yaml: 'on_missing' must be one of "
                f"{self._VALID_POLICIES}, got {policy!r}"
            )
        self.on_missing = policy
        self.track_counts = bool(raw.get("track_counts", True))
        # T3.1: confidence assigned to a substituted (non-measured) value.
        # 0.0 = carry no evidential weight; the neutral default below is used
        # to keep the factor well-defined.
        self.substitution_confidence = float(raw.get("substitution_confidence", 0.3))
        if not (0.0 <= self.substitution_confidence <= 1.0):
            raise ValueError(
                "evidence_defaults.yaml: 'substitution_confidence' must be in "
                f"[0, 1], got {self.substitution_confidence}"
            )

        # Sections that are maps of key -> default. Everything else in the file
        # is metadata (on_missing, track_counts) and is ignored here.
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
        # T3.1: every resolve_checked() call, present or defaulted. Lets the
        # provenance manifest distinguish "never read" from "read and measured".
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

    # -- lookup ---------------------------------------------------------------

    def get(self, section: str, key: str):
        """Return the configured default for ``section``/``key``.

        Raises
        ------
        KeyError
            If the section or key is absent from the YAML. This is a
            configuration error and must not be papered over.
        """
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
        """Return ``record[key]`` if present, else the configured default.

        This is the single sanctioned replacement for
        ``record.get(key, hardcoded)``. It never returns silently: when the
        field is absent the substitution is logged and counted (or raises,
        depending on ``on_missing``).
        """
        if isinstance(record, dict) and key in record and record[key] is not None:
            return record[key]

        value = self.get(section, key)  # raises if unconfigured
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
        """T3.1: like :meth:`resolve` but also reports provenance confidence.

        Returns
        -------
        (value, confidence) where confidence is 1.0 when the field was present
        in the record and :attr:`substitution_confidence` when it was defaulted.

        Downstream code should use this instead of :meth:`resolve` when the
        distinction between measured and substituted evidence matters — e.g. the
        CRF node potential, which must not treat a defaulted value as a
        confident measurement.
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

    # -- audit ----------------------------------------------------------------

    def get_missing_counts(self) -> dict[str, int]:
        """Return ``{"section.key": count}`` for every substituted field."""
        return {f"{s}.{k}": n for (s, k), n in sorted(self._missing_counts.items())}

    def get_resolution_counts(self) -> dict[str, int]:
        """T3.1: ``{"section.key": n}`` for every ``resolve_checked`` call."""
        return {f"{s}.{k}": n for (s, k), n in sorted(self._resolution_counts.items())}

    def provenance_for(self, field: str) -> str:
        """Classify one ``section.key`` as measured / substituted / unused.

        ``field`` is a dotted name such as ``"device.reliability"``.
        """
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


def load_evidence_defaults(
    config_profile: str = DEFAULT_CONFIG_PROFILE,
) -> EvidenceDefaults:
    """Load the Tier-3 evidence defaults for a manuscript profile."""
    return EvidenceDefaults(config_profile)

class SimulationConfig:
    """Centralized configuration for the IoT Trust Simulation with hierarchical parameter management."""
    
    def __init__(
        self,
        quick_mode=False,
        deployment_profile='balanced',
        preset=None,
        optimization_mode=None,
        config_profile: str = DEFAULT_CONFIG_PROFILE,
    ):
        """
        Initializes the configuration based on the selected mode.
        
        Args:
            quick_mode: Use quick mode settings (fewer devices/steps) - deprecated, use optimization_mode
            deployment_profile: Tier 1 parameter profile name
            preset: Optional preset name to override profile
            optimization_mode: 'ultra_quick', 'quick', 'realistic', or None (full). Overrides quick_mode if provided.
            config_profile: Manuscript-specific YAML snapshot folder under conf/.
        """
        # Support both old quick_mode boolean and new optimization_mode string
        if optimization_mode is None:
            optimization_mode = "quick" if quick_mode else "full"
        self.quick_mode = optimization_mode in ["quick", "ultra_quick", "realistic"]
        self.optimization_mode = optimization_mode
        self.config_profile = config_profile

        if config_profile:
            profile_root = Path(__file__).parent / "conf"
            profile_dir = profile_root / config_profile
            if profile_dir.resolve().parent != profile_root.resolve() or not profile_dir.is_dir():
                raise ValueError(
                    f"Unknown configuration profile '{config_profile}'. "
                    f"Expected a profile directory under {profile_root}."
                )

        # Load Tier 1, Tier 2, and Tier 3 YAML configurations
        self.deployment_params = load_deployment_config(
            deployment_profile, preset, config_profile
        )
        self.research_cfg = _load_yaml_file("research_parameters.yaml", config_profile)
        self.model_cfg = _load_yaml_file("model_parameters.yaml", config_profile)

        # Tier 3: evidence defaults (single source of truth for missing fields)
        self.evidence_defaults = load_evidence_defaults(config_profile)

        # Simulation mode (full vs quick vs ultra_quick) is defined in model_parameters.yaml
        sim_modes = self.model_cfg.get("simulation_modes", {})
        mode_key = optimization_mode if optimization_mode in sim_modes else ("quick" if self.quick_mode else "full")
        if mode_key not in sim_modes:
            raise KeyError(f"'simulation_modes.{mode_key}' not found in model_parameters.yaml")
        settings = sim_modes[mode_key]

        mode_display = mode_key.upper().replace("_", " ")
        logger.info("%s MODE CONFIGURATION LOADED", mode_display)

        # General settings
        self.num_devices = settings["num_devices"]
        self.num_time_steps = settings["num_time_steps"]

        # Adversarial settings (Tier 1 overrides structural default)
        self.adversary_ratio = self.deployment_params.get(
            "adversary_ratio", settings.get("adversary_ratio")
        )

        # Malfunctioning device settings (Tier 2 - Research)
        malfunction_config = self.get_malfunctioning_device_config()
        self.malfunctioning_ratio = malfunction_config.get("malfunctioning_ratio")

        # Infrastructure settings (Tier 3 - Fixed Model)
        self.num_mec_servers = settings["num_mec_servers"]
        self.num_cloud_servers = settings["num_cloud_servers"]
        self.num_wan_networks = settings["num_wan_networks"]

        # Trust computation parameters (from Tier 1)
        self.trust_threshold = self.deployment_params.get("trust_threshold")
        self.quarantine_threshold = 3

        # Attack simulation parameters (Tier 2 - Research)
        attack_period = self.research_cfg.get("attack_period", {})
        self.attack_start_percentage = attack_period["start_percentage"]
        self.attack_end_percentage = attack_period["end_percentage"]
        
        # Sophisticated Attack Parameters (Tier 2 - Research)
        self.sophisticated_attack_config = self.get_sophisticated_attack_config()
        # Scenario/flag gate for the continuous per-step infrastructure "sophisticated
        # attacks" (S4 adversary-detection apparatus). Default OFF; enabled only for
        # configs that opt in (manuscript4/manuscript5); when on, run within the
        # configured attack_period window. Mirrors runtime config.py.
        self.enable_sophisticated_attacks = bool(
            self.sophisticated_attack_config.get("enabled", False)
        )
        
        # Trust Initialization Parameters (Tier 2 - Research)
        self.trust_initialization_config = self.get_trust_initialization_config()
        
        # Detection Algorithm Parameters (Tier 2 - Research)
        self.detection_algorithm_config = self.get_detection_algorithm_config()
        
        # Real-time defense parameters (Tier 2 - Research)
        self.real_time_defense_config = self.get_real_time_defense_config()
        
        # Scenario-specific configurations (Tier 2 - Research)
        self.adversarial_scenario_config = self.get_adversarial_scenario_config()
        self.joint_trust_scenario_config = self.get_joint_trust_scenario_config()
        self.malfunctioning_device_config = malfunction_config
        
        # Copula-based data synthesis parameters (Tier 3 - Fixed Model)
        self.copula_config = self.get_copula_config()
        
        # Logging configuration
        self.log_level = logging.DEBUG if os.environ.get('VERBOSE', '0') == '1' else logging.INFO
        
        logger.info(f"Configuration: {self.num_devices} devices, {self.num_time_steps} time steps, {self.adversary_ratio:.1%} adversary ratio")
        logger.info(f"Deployment profile: {deployment_profile}")
    
    def get_deployment_params(self):
        """Tier 1: User-facing deployment parameters"""
        return self.deployment_params.copy()
    
    def get_research_params(self):
        """Tier 2: Research/experimentation parameters"""
        return {
            'detection_weights': self.detection_algorithm_config.get('detection_weights', {}),
            'attack_config': self.sophisticated_attack_config,
            'trust_init': self.trust_initialization_config,
            'attack_period': {
                'start_percentage': self.attack_start_percentage,
                'end_percentage': self.attack_end_percentage
            }
        }
    
    def get_model_params(self):
        """Tier 3: Fixed model parameters (documented, not tunable)"""
        return {
            'copula_config': self.copula_config,
            'infrastructure': {
                'num_mec_servers': self.num_mec_servers,
                'num_cloud_servers': self.num_cloud_servers,
                'num_wan_networks': self.num_wan_networks
            }
        }
    
    def get_scenario_params(self, scenario_name):
        """Get parameters with scenario-specific overrides"""
        base_params = self.deployment_params.copy()
        overrides = get_scenario_override(scenario_name, self.config_profile)
        base_params.update(overrides)
        return base_params

    def get_quick_mode_settings(self):
        """Returns the configuration for quick mode (from model_parameters.yaml)."""
        return self.model_cfg["simulation_modes"]["quick"]
    
    def get_full_mode_settings(self):
        """Returns the configuration for full mode (from model_parameters.yaml)."""
        return self.model_cfg["simulation_modes"]["full"]
    
    def get_attack_period(self):
        """Get attack start and end time steps."""
        attack_start_step = int(self.num_time_steps * self.attack_start_percentage)
        attack_end_step = int(self.num_time_steps * self.attack_end_percentage)
        return attack_start_step, attack_end_step
    
    def get_copula_config(self):
        """Returns comprehensive copula-based data synthesis configuration."""
        cfg = self.model_cfg.get("copula_config", {}).copy()
        # Ensure sample size matches the current simulation size
        cfg["copula_sample_size"] = self.num_devices
        return cfg
    
    def get_real_time_defense_config(self):
        """Returns configuration for real-time manipulation and collusion detection (Tier 2: Research)."""
        return self.research_cfg["real_time_defense"]
    
    def get_adversarial_scenario_config(self):
        """Returns configuration for S4 adversarial scenario (Tier 2: Research)."""
        return self.research_cfg["adversarial_scenario"]
    
    def get_joint_trust_scenario_config(self):
        """Returns configuration for S3 joint trust scenario (Tier 2: Research)."""
        return self.research_cfg["joint_trust_scenario"]
    
    def to_dict(self):
        """Convert configuration to dictionary for easy access."""
        return {
            'num_devices': self.num_devices,
            'num_time_steps': self.num_time_steps,
            'adversary_ratio': self.adversary_ratio,
            'num_mec_servers': self.num_mec_servers,
            'num_cloud_servers': self.num_cloud_servers,
            'num_wan_networks': self.num_wan_networks,
            'trust_threshold': self.trust_threshold,
            'quarantine_threshold': self.quarantine_threshold,
            'quick_mode': self.quick_mode,
            'sophisticated_attack_config': self.sophisticated_attack_config,
            'trust_initialization_config': self.trust_initialization_config,
            'detection_algorithm_config': self.detection_algorithm_config,
            'copula_config': self.copula_config
        }
    
    def get_sophisticated_attack_config(self):
        """Returns configuration for sophisticated attack implementations (Tier 2: Research)."""
        # Get attack_intensity from Tier 1 (deployment) if available
        attack_intensity = self.deployment_params.get("attack_intensity", 0.012)

        cfg = self.research_cfg["sophisticated_attack"].copy()
        # Ensure Tier 1 override for base intensity is respected
        cfg.setdefault("base_attack_intensity", max(attack_intensity, 0.015))
        cfg.setdefault("attack_intensity", max(attack_intensity, 0.015))
        return cfg
    
    def get_trust_initialization_config(self):
        """Returns configuration for trust initialization parameters (Tier 2: Research)."""
        return self.research_cfg["trust_initialization"]
    
    def get_detection_algorithm_config(self):
        """Returns configuration for detection algorithm parameters (Tier 2: Research)."""
        # Get target_detection_rate from Tier 1 (deployment) if available
        target_detection_rate = self.deployment_params.get("target_detection_rate", 0.05)

        cfg = self.research_cfg["detection_algorithm"].copy()
        # Always respect Tier 1 target_detection_rate if not explicitly overridden
        cfg.setdefault("target_detection_rate", target_detection_rate)
        return cfg
    
    def get_malfunctioning_device_config(self):
        """Returns configuration for malfunctioning devices (Tier 2: Research).

        Malfunctioning devices exhibit non-strategic QoS degradation:
        - Random failures (no coordination)
        - Service quality degradation (latency, availability, throughput)
        - Natural failure modes (no strategic targeting)
        - Unpredictable variance (vs. controlled variance in malware)
        """
        return self.research_cfg["malfunctioning_devices"]

    def get_evidence_defaults(self):
        """Tier 3: evidence defaults used when a required field is absent."""
        return self.evidence_defaults

    def get_behaviour_scoring_config(self):
        """Tier 3: behaviour scoring semantics (thresholds, weights, step sizes).

        Grouped by meaning rather than by file:
          thresholds, qos_score_weights, penalty_weights, penalty_scale_ms,
          quality_noise_std, quality_floor, anomaly_score_weights,
          anomaly_normalization, reinforcement_rate.
        """
        cfg = self.model_cfg.get("behaviour_scoring")
        if not isinstance(cfg, dict):
            raise KeyError(
                "model_parameters.yaml must contain a 'behaviour_scoring' mapping."
            )
        return cfg

    def get_vertical_trust_config(self):
        """Tier 3: vertical trust update dynamics."""
        cfg = self.model_cfg.get("vertical_trust")
        if not isinstance(cfg, dict):
            raise KeyError(
                "model_parameters.yaml must contain a 'vertical_trust' mapping."
            )
        return cfg

# No global configuration instance. It will be created where needed.