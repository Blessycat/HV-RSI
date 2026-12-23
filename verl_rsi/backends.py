"""A campaign keeps one rollout backend and one Megatron engine throughout."""
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Rollout:
    name: str
    label: str

    def branch_dirs(self, device):
        training = ("verl/workers/engine/megatron/",)
        if device == "npu":
            training += ("verl/workers/engine/mindspeed/",)
        return ((f"verl/workers/rollout/{self.name}_rollout/",), training)

    @property
    def metadata(self) -> dict[str, str]:
        return {"rollout_backend": self.name, "training_backend": "megatron"}

    def bank_path(self, out: Path, device="cuda") -> Path:
        if device == "npu":
            return out / f"experience_bank.npu.{self.name}.json"
        # Earlier releases only ran SGLang. Preserve those lessons without importing
        # SGLang results into a vLLM campaign.
        return out / ("experience_bank.json" if self.name == "sglang" else "experience_bank.vllm.json")


ROLLOUTS = {"sglang": Rollout("sglang", "SGLang"), "vllm": Rollout("vllm", "vLLM")}
DEFAULT_ROLLOUT = "sglang"
