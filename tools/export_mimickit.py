"""Writes a MimicKit checkpoint from a policy of train_deepmimic.py or train_amp.py, to use with MimicKit as its own models
(test, visualize, continue training). Run in MimicKit's Python environment:

    python tools/export_mimickit.py runs/amp.npz amp.pt

The task comes from the file: an AMP policy carries its discriminator. Networks smaller than MimicKit's [1024, 512] are padded
with zero units (the same functions); the observation normalizers are converted (mmp_ppo divides by std + 0.01).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    src, dst = (os.path.abspath(p) for p in sys.argv[1:])
    amp = "d0W" in np.load(src).files
    if amp:
        from tools.eval_amp import to_mimickit
        env, agent = "amp_location_humanoid_env.yaml", "amp_task_humanoid_agent.yaml"
    else:
        from tools.eval_deepmimic import to_mimickit
        env, agent = "deepmimic_humanoid_env.yaml", "deepmimic_humanoid_ppo_agent.yaml"
    to_mimickit(src, dst)
    print(f"{'AMP location' if amp else 'DeepMimic spin kick'} policy -> {dst}\nIn MimicKit's folder, to watch it:\n"
          f"  python mimickit/run.py --mode test --num_envs 4 --visualize true --model_file {dst} --engine_config data/engines/newton_engine.yaml "
          f"--env_config data/envs/{env} --agent_config data/agents/{agent}")


if __name__ == "__main__":
    main()
