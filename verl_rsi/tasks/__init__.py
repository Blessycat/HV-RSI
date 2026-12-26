"""Task selection for new and legacy experiments."""


def task_for(cfg):
    if cfg.get("task", "rl") == "rl":
        from .rl import RLTask
        return RLTask(cfg)
    raise ValueError("unsupported optimization task")
