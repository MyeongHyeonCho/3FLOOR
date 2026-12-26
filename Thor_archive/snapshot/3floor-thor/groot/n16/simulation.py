"""Isolated LIBERO simulator driven through a private, inherited pipe."""
import sys
import traceback
from multiprocessing.connection import Connection
from sim_env import LiberoEnv, _get_suite
import numpy as np
import torch


def state(obs, env):
    robot = obs["robot_state"]
    return dict(image=obs["pixels"]["image"], wrist=obs["pixels"]["image2"],
                pos=robot["eef"]["pos"], quat=robot["eef"]["quat"],
                gripper=robot["gripper"]["qpos"], prompt=env.task_description)


def main():
    con = Connection(int(sys.argv[1]))
    env = None
    try:
        while True:
            msg = con.recv()
            if msg is None:
                return
            if isinstance(msg, tuple):
                if env is not None:
                    env.close()
                suite, task, init, seed, keep_trace = msg
                frames = []
                env = LiberoEnv(_get_suite(suite), task, suite, episode_index=init, obs_type="pixels_agent_pos")
                torch.manual_seed(seed)
                np.random.seed(seed)
                obs, _ = env.reset(seed=seed)
                step = 0
                done, success = False, False
            else:
                for action in msg:
                    if keep_trace and step % 4 == 0:
                        frames.append(obs["pixels"]["image"][::-1, ::-1].copy())
                    obs, _, term, trunc, info = env.step(action)
                    step += 1
                    success = bool(info.get("final_info", info)["is_success"])
                    done = bool(term or trunc or step >= env._max_episode_steps)
                    if done:
                        break
            trace = frames if done and not success and keep_trace else None
            con.send((state(obs, env), step, env._max_episode_steps, done, success, trace))
    except EOFError:
        pass
    except Exception:
        con.send({"error": traceback.format_exc()})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
