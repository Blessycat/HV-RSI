"""Test-only adapter. Synthetic records exercise the contract, never benchmark hardware."""
import json
import sys

from . import Branch, RLAdapter, Setup


class Fixture(RLAdapter):
    name = "fixture"
    framework = "FixtureRL"
    training_backend = "test-train"
    rollouts = {"test-sample": "TestSampler"}
    marker = "sample.py"
    supported_flags = ("adapter_config",)

    def mode(self, args):
        if args.adapter_config is None:
            return (args.repo / "mode").read_text()
        cfg = json.loads(args.adapter_config.read_text())
        if set(cfg) != {"mode"} or cfg["mode"] not in ("good", "late", "bad"):
            raise ValueError("unsupported fixture configuration")
        return cfg["mode"]

    def check(self, args, policy, *, baseline_only):
        self.mode(args)
        return {"accepted": (args.repo / self.marker).is_file(), "adapter": self.name}

    def setup(self, args, policy):
        return Setup(inputs={}, workload={"FIXTURE_MODE": self.mode(args)})

    def branches(self, cfg):
        return (Branch("sample.json", "sampling", {"width": ("FIXTURE_WIDTH", 1, 1, 4)}, {"width": 2}),)

    def command(self, trial):
        return [sys.executable, "-B", "sample.py", str(trial.policy.steps)]

    def parse(self, lines):
        # This format has no veRL fields. All six required metrics use the common RL units.
        rows = {}
        for line in lines:
            if not line.startswith("SAMPLE "):
                continue
            step, seconds, score = json.loads(line[7:])
            if step in rows:
                raise ValueError("duplicate fixture step")
            rows[step] = dict(tokens=120, throughput=120 / seconds, step_time_s=seconds,
                              loss=0.01, kl=0.01, reward=score)
        return rows


ADAPTER = Fixture()
