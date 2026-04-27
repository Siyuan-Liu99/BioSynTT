from myosuite.utils import gym; register=gym.register
from myosuite.envs.env_variants import register_env_variant
from myosuite.envs.myo.myobase import register_env_with_variants 
import os
import numpy as np
import collections
from src.definitions import MYOSUITE_DIR

myosuite_path = os.path.join(MYOSUITE_DIR, "envs", "myo")

register_env_with_variants(id='CustommyoChallengeTableTennisP1-v0',
        entry_point='src.envs.Customtabletennis_v0:TableTennisEnvV0',
        max_episode_steps=300,
        kwargs={
            'model_path':  myosuite_path + '/assets/arm/myoarm_tabletennis.xml',
            'normalize_act': True,
            'ball_xyz_range': {'high':[-1.20, -0.45, 1.5], 'low':[-1.25, -0.5, 1.4]},
            'frame_skip': 5,
        }
    )   
 
register_env_with_variants(id='CustommyoChallengeTableTennisP2-v0',
        entry_point='src.envs.CustomtabletennisP2_v0:TableTennisEnvV0',
        max_episode_steps=300,
        kwargs={
            'model_path':  myosuite_path + '/assets/arm/myoarm_tabletennis.xml', 
            'normalize_act': True,
            'ball_qvel': True, 
            'paddle_mass_range': (0.10, 0.15),
            'qpos_noise_range': None,
            'ball_xyz_range': {'high':[0.8, 0.5, 1.5], 'low':[-1.25, -0.5, 1.4]}, 
            'ball_friction_range': { 'high': [1.1, 0.006, 0.00003], 'low': [0.9, 0.004, 0.00001]},
            'frame_skip': 5,
        }
    )

register_env_with_variants(id='CustommyoChallengeTableTennisP2Traj-v0',
        entry_point='src.envs.CustomtabletennisP2_v1:TableTennisEnvV0',
        max_episode_steps=300,
        kwargs={
            'model_path':  myosuite_path + '/assets/arm/myoarm_tabletennis.xml', 
            'normalize_act': True,
            'ball_qvel': True, 
            'paddle_mass_range': (0.10, 0.15),
            'qpos_noise_range': None,
            'ball_xyz_range': {'high':[0.8, 0.5, 1.5], 'low':[-1.25, -0.5, 1.4]}, 
            'ball_friction_range': { 'high': [1.1, 0.006, 0.00003], 'low': [0.9, 0.004, 0.00001]},
            'frame_skip': 5,
        }
    )
 
register_env_with_variants(id='CustommyoChallengeTableTennisP2TrajOut-v0',
        entry_point='src.envs.CustomtabletennisP2_v2:TableTennisEnvTrajOutV0',
        max_episode_steps=300,
        kwargs={
            'model_path':  myosuite_path + '/assets/arm/myoarm_tabletennis.xml', 
            'normalize_act': True,
            'ball_qvel': True, 
            'paddle_mass_range': (0.10, 0.15),
            'qpos_noise_range': None,
            'ball_xyz_range': {'high':[0.8, 0.5, 1.5], 'low':[-1.25, -0.5, 1.4]}, 
            'ball_friction_range': { 'high': [1.1, 0.006, 0.00003], 'low': [0.9, 0.004, 0.00001]},
            'frame_skip': 5,
        }
    )

register_env_with_variants(id='CustommyoChallengeTableTennisP2Out-v0',
        entry_point='src.envs.CustomtabletennisP2Out_v0:TableTennisEnvOutV0',
        max_episode_steps=300,
        kwargs={
            'model_path':  myosuite_path + '/assets/arm/myoarm_tabletennis.xml', 
            'normalize_act': True,
            'ball_qvel': True, 
            'paddle_mass_range': (0.10, 0.15),
            'qpos_noise_range': None,
            'ball_xyz_range': {'high':[0.8, 0.5, 1.5], 'low':[-1.25, -0.5, 1.4]}, 
            'ball_friction_range': { 'high': [1.1, 0.006, 0.00003], 'low': [0.9, 0.004, 0.00001]},
            'frame_skip': 5,
        }
    ) 