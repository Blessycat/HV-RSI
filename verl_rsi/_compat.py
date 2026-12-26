"""v0.5 direct-constructor defaults. New campaigns supply task-specific values explicitly."""
from pathlib import Path

REFERENCES = Path(__file__).resolve().parent / "resources/verl_history.json"
LEGACY_ENGINES = ("sglang", "vllm")
LEGACY_SETTINGS = ("verl_rsi_rollout.json", "verl_rsi_actor.json")
