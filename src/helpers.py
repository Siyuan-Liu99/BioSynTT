import os
import random
from src.envs.environment_factory import EnvironmentFactory
from stable_baselines3.common.vec_env.subproc_vec_env import SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecNormalize 

def make_parallel_envs(
    env_config,
    num_env,
    tensorboard_log=None,
    seed=0,
    max_episode_steps=None
):
    def make_env(seed):
        def _thunk():
            env_config["seed"] = seed
            env = EnvironmentFactory.create(**env_config)
            if max_episode_steps is not None:
                env._max_episode_steps = max_episode_steps
            env = Monitor(env, tensorboard_log)
            return env
        return _thunk
    
    return SubprocVecEnv([make_env(i + seed) for i in range(num_env)])

def create_vec_env(
    config,
    num_envs=1,
    load_path=None,
    checkpoint_num=None,
    tensorboard_log=None,
    seed=0,
    max_episode_steps=None
):
    envs = make_parallel_envs(
        config,
        num_envs,
        tensorboard_log=tensorboard_log,
        seed=seed,
        max_episode_steps=max_episode_steps
    )
    if load_path is None:
        print(f"Creating a new environment for {config['env_name']}")
        envs = VecNormalize(
            envs, norm_obs=True
        )
    else:
        env_path = os.path.join(
            load_path, f"{config['env_name']}_{checkpoint_num}.pkl"
        )
        if os.path.exists(env_path):
            envs = VecNormalize.load(env_path, envs)
        else:
            env_path = os.path.join(
                load_path, f"rl_model_vecnormalize_{checkpoint_num}_steps.pkl"
            ) 
            if os.path.exists(env_path):
                envs = VecNormalize.load(env_path, envs)     
            else:
                print(f"Creating a new environment for {config['env_name']}")
                envs = VecNormalize(
                    envs, norm_obs=True
                )
    return envs
