"""A campaign keeps one rollout backend and one Megatron engine throughout."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Rollout:
    name: str
    label: str

    @property
    def source_dirs(self) -> tuple[str, str]:
        return (f"verl/workers/rollout/{self.name}_rollout/", "verl/workers/engine/megatron/")

    @property
    def metadata(self) -> dict[str, str]:
        return {"rollout_backend": self.name, "training_backend": "megatron"}

    def bank_path(self, out: Path) -> Path:
        # Earlier releases only ran SGLang. Preserve those lessons without importing
        # SGLang results into a vLLM campaign.
        return out / ("experience_bank.json" if self.name == "sglang" else "experience_bank.vllm.json")


ROLLOUTS = {"sglang": Rollout("sglang", "SGLang"), "vllm": Rollout("vllm", "vLLM")}
DEFAULT_ROLLOUT = "sglang"
