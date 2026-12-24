"""Optional veRL v1 single-turn pairing, using SGLang's native per-request sampler."""
from __future__ import annotations

from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop

from .diagnostics import request_seed
from .seed_plugin import record


class PairedSingleTurnAgentLoop(SingleTurnAgentLoop):
    async def run(self, sampling_params, **kwargs):
        seed = request_seed(self.rollout_config.seed, kwargs["global_steps"], kwargs["index"], kwargs["session_id"])
        record("sent", [f"{int(kwargs['global_steps'])} {seed}\n"])
        # veRL may share sampling_params across sessions. Never mutate that object.
        return await super().run(dict(sampling_params, sampling_seed=seed), **kwargs)
