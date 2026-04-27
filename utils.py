import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from collections import deque as dq
import os 

class TensorboardCallback(BaseCallback):
    def __init__(self, env_name, info_keywords, verbose=0):
        super().__init__(verbose=verbose)
        self.env_name = "CustommyoChallengeTableTennisP2"
        self.info_keywords = info_keywords
        self.rollout_info = {}
        
    def _on_rollout_start(self):
        self.rollout_info = {key: [] for key in self.info_keywords}
        
    def _on_step(self):
        for key in self.info_keywords:
            vals = [info[key] for info in self.locals["infos"]]
            self.rollout_info[key].extend(vals)
        return True
    
    def _on_rollout_end(self):
        for key in self.info_keywords:
            self.logger.record(f"{self.env_name}/" + key, np.mean(self.rollout_info[key]))
  