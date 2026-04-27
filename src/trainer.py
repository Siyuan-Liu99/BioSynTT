import json
import os
import pickle
from dataclasses import dataclass, field
from typing import List
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize
from src.policy.policies import (
    BioSynRecurrentActorCriticPolicy, 
    BioSynActorCriticPolicy,
    )


@dataclass
class Trainer:

    envs: VecNormalize                              
    env_config: dict                   
    seed: int       
    load_model_path: str                    
    log_dir: str                                       
    use_recurrent: bool = False                    
    model_config: dict = field(default_factory=dict)   
    callbacks: List[BaseCallback] = field(default_factory=list)  
    timesteps: int = 10_000_000             
    
    def __post_init__(self):
        self.dump_configs(path=self.log_dir)
        self.agent = self._init_agent()

    def dump_configs(self, path: str) -> None:
        with open(os.path.join(path, "env_config.json"), "w", encoding="utf8") as f:
            json.dump(self.env_config, f, indent=4, default=lambda _: '<not serializable>')
        with open(os.path.join(path, "model_config.json"), "w", encoding="utf8") as f:
            json.dump(self.model_config, f, indent=4, default=lambda _: '<not serializable>')

    def _init_agent(self):
        algo_class = self.get_algo_class()
        if self.load_model_path is not None:
            return algo_class.load(
                self.load_model_path,
                env=self.envs,
                tensorboard_log=self.log_dir,
                custom_objects=self.model_config,
            )
        print("\nNo model path provided. Initializing new model.\n")
        return algo_class(
                        policy=BioSynRecurrentActorCriticPolicy,
                        env=self.envs,
                        seed = self.seed,
                        verbose=2,
                        tensorboard_log=self.log_dir,
                        **self.model_config,
        )  
        
    def train(self) -> None:
        self.agent.learn(
            total_timesteps=self.timesteps,
            callback=self.callbacks,
            reset_num_timesteps=False,
        )

    def save(self) -> None:
        self.agent.save(os.path.join(self.log_dir, "final_model.zip"))
        self.envs.save(os.path.join(self.log_dir, "final_env.pkl"))
 
    def get_algo_class(self):
        if self.use_recurrent:
            return RecurrentPPO
        elif not self.use_recurrent:
            return PPO
        else:
            raise ValueError("Unknown algorithm", self.use_recurrent)