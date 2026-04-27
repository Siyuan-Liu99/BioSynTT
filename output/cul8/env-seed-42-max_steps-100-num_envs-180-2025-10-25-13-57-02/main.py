import os 
os.environ["MUJOCO_GL"] = "egl" 
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import glob
import json
import shutil
import datetime
import argparse
import src.envs
from utils import *
import numpy as np
import torch as th
import torch.nn as nn
from myosuite import gym 
from src.envs.environment_factory import EnvironmentFactory
from stable_baselines3.common.callbacks import CheckpointCallback
from src.definitions import ROOT_DIR, ENV_INFO, MYOSUITE_DIR, MODEL_PATTERN, get_number
from src.trainer import Trainer
from src.helpers import create_vec_env
import multiprocessing as mp


parser = argparse.ArgumentParser(description="Main script to train an msk grasping agent")
parser.add_argument("--load_path", type=str, default='output/cul7/env-seed-123-max_steps-100-num_envs-180-2025-10-23-14-10-16', help="Path to the experiment to load") 
parser.add_argument("--checkpoint_num", type=int, default=709200000, help="Number of the checkpoint to load")    

parser.add_argument("--env_name",type=str,default="CustommyoChallengeTableTennisP2TrajOut", help="Name of the environment",)
parser.add_argument("--max_episode_steps", type=int, default=100, help="Max episode steps")
 
#learning parameters 10_000_000
parser.add_argument("--num_steps", type=int, default=216_000_000 + 1,  help="Number of training steps once an environment is sampled")
parser.add_argument("--save_test_every", type=int, default=60000, help="Save a checkpoint and test policy every N number of steps")
parser.add_argument("--num_envs", type=int, default=180, help="Number of parallel environments")
# steps per save =  180 * 60000 = 10_800_000 
#recurrent ppo and biosyn 
#ppo parameters 288000000 + 216000000 = 504000000
parser.add_argument("--seed", type=int, default=42, help="Seed for random number generator")
parser.add_argument("--recurrent_ppo", action="store_true", default=True, help="Flag to use recurrent PPO")
parser.add_argument('--use_biosyn', action='store_true', default=True, help='Flag to use biosyn')
parser.add_argument('--use_sep_perturb', action='store_true', default=True, help='Flag to use separate perturbation for policy and value')
parser.add_argument('--use_sep_mlp', action='store_true', default=True, help='Flag to use separate mlp for policy and value')
parser.add_argument('--use_sde', action='store_true', default=False, help='Flag to use SDE')
parser.add_argument("--steps_per_env", type=int, default=512, help="Steps per environment")
parser.add_argument("--batch_size", type=int, default=2048, help="Size of the minibatch")   # 150 * 6 = 900      
parser.add_argument("--n_epochs", type=int, default=5, help="Size of the epoch")                        
parser.add_argument("--network_arch", type=int, nargs="*", default=[256, 256, 256, 150], help="Hidden layer size")
parser.add_argument('--gamma', type=float, default=0.99, help='Discount factor for the agent')
parser.add_argument('--gae_lambda', type=float, default=0.95, help='GAE lambda parameter')
parser.add_argument('--max_grad_norm', type=float, default=0.7, help='Max gradient norm for the agent')
parser.add_argument('--ent_coef', type=float, default=1e-5, help='Entropy coefficient for the agent')
parser.add_argument('--log_std_init', type=float, default=0.0, help='Initial log standard deviation')
parser.add_argument('--std_reg', type=float, default=0.0, help='Additional independent std for the multivariate gaussian (only for biosyn)')
parser.add_argument('--device', type=str, default="cuda", help='Device, cuda or cpu')
parser.add_argument('--freq', type=int, default=1, help='SDE sample frequency')
parser.add_argument('--use_expln', action='store_true', default=True, help='Flag to use expln')
parser.add_argument('--orthogonal_init', action='store_true', default=False, help='Flag to use orthogonal initialization')

parser.add_argument("--solved_weight", type=float, default=0.0)                  
parser.add_argument("--reach_dist_weight", type=float, default=0.0)                  
parser.add_argument("--act_weight", type=float, default=0.0)                          
parser.add_argument("--pose_weight", type=float, default=0.0)                         
parser.add_argument("--waist_pose_weight", type=float, default=0.0)                   
parser.add_argument("--arm_pose_weight", type=float, default=0.0)                     
parser.add_argument("--drop_weight", type=float, default=5.0)                         
parser.add_argument("--palm_handle_dist_weight", type=float, default=10.0)            
parser.add_argument("--tip_dist_weight", type=float, default=10.0)                    
parser.add_argument("--quat_align_weight", type=float, default=30.0)                  
parser.add_argument("--target_pos_align_weight", type=float, default=50.0)            
parser.add_argument("--target_pos_align_YZ_weight", type=float, default=0.0)        
parser.add_argument("--hit_ball_weight", type=float, default=10.0)                    
parser.add_argument("--own_half_weight", type=float, default=0.0)                     
parser.add_argument("--opponent_half_weight", type=float, default=0.0)                
parser.add_argument("--wrong_hit_weight", type=float, default=0.0)                    
parser.add_argument("--target_pos_weight", type=float, default=0.0)                   
parser.add_argument("--ball_target_pos_weight", type=float, default=0.0)              
parser.add_argument("--paddle_x_weight", type=float, default=10.0)                    
parser.add_argument("--paddle_y_weight", type=float, default=10.0)                    
parser.add_argument("--paddle_z_weight", type=float, default=10.0)                    
parser.add_argument("--paddle_vel_weight", type=float, default=0.0)                   
parser.add_argument('--paddle_grasp', type=float, default=0.0)                        
parser.add_argument('--open_hand', type=float, default=0.0)                           
parser.add_argument('--pelvis_pos', type=float, default=0.0)                          
parser.add_argument('--shoulder_pose', type=float, default=0.0)                       
parser.add_argument('--hit_vel_weight', type=float, default=0.0)                      
parser.add_argument('--x_hit_vel_weight', type=float, default=0.0)                    
parser.add_argument('--y_hit_vel_weight', type=float, default=0.0)                    
parser.add_argument('--z_hit_vel_weight', type=float, default=0.0)                    
parser.add_argument('--pelvis_x_vel_weight', type=float, default=0.0)                 

parser.add_argument("--drop_th", type=float, default=0.05)
parser.add_argument("--ball_qvel", action='store_true', default=True, help="Random velocity of the ball")
parser.add_argument("--paddle_mass_range_min", type=float, default=0.09)
parser.add_argument("--paddle_mass_range_max", type=float, default=0.16)
parser.add_argument("--hit_time_window", type=float, default=0.05)

# ball
parser.add_argument("--ball_x_min", type=float, default=-1.25)
parser.add_argument("--ball_y_min", type=float, default=-0.5)
parser.add_argument("--ball_z_min", type=float, default=1.4)
parser.add_argument("--ball_x_max", type=float, default=0.8)
parser.add_argument("--ball_y_max", type=float, default=0.5)
parser.add_argument("--ball_z_max", type=float, default=1.5)
# ball_friction_range
parser.add_argument("--ball_frac_x_min", type=float, default=0.9)
parser.add_argument("--ball_frac_y_min", type=float, default=0.004)
parser.add_argument("--ball_frac_z_min", type=float, default=0.00001)
parser.add_argument("--ball_frac_x_max", type=float, default=1.1)
parser.add_argument("--ball_frac_y_max", type=float, default=0.006)
parser.add_argument("--ball_frac_z_max", type=float, default=0.00003)

args = parser.parse_args()
nowtime = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
 
TENSORBOARD_LOG = (
    os.path.join(ROOT_DIR, "output", "cul8",
    f"env-seed-{args.seed}-max_steps-{args.max_episode_steps}-num_envs-{args.num_envs}-{nowtime}"
    )
)
  
if os.path.isdir(TENSORBOARD_LOG):
    # The folder already exists, then we resume the training if there are already checkpoints
    load_path = TENSORBOARD_LOG
    model_list = sorted(
        glob.glob(os.path.join(load_path, MODEL_PATTERN)),
        key=get_number,
    )
    checkpoints_list = [get_number(el) for el in model_list]
    if len(checkpoints_list) > 0:
        checkpoint = max(checkpoints_list)
    else:
        print(f"WARNING: No checkpoints at the given path {load_path}, let's see if there is a model at the cli path")
        load_path = args.load_path
        checkpoint = None
else:
    # There is no such training with this setup
    load_path = args.load_path
if load_path is not None:
    experiment_name = load_path.split("/")[-1]
    if args.checkpoint_num is None:
            # Get the list of checkpoints
            model_list = sorted(
                glob.glob(os.path.join(load_path, MODEL_PATTERN)),
                key=get_number,
            )
            checkpoints_list = [get_number(el) for el in model_list]
            if len(checkpoints_list) > 0:
                checkpoint = max(checkpoints_list)
            else:
                print(f"WARNING: No checkpoints in the given path {load_path}, starting a new training")
                checkpoint = None
    else:
        checkpoint = args.checkpoint_num
    if checkpoint is None:
        model_path = None
        print("Creating a new model")
    else:
        model_path = os.path.join(
            ROOT_DIR, load_path, f"rl_model_{checkpoint}_steps.zip"
        )
        print("loading model from ", model_path)
else:
    experiment_name = None
    model_path = None
    checkpoint = None
    
weighted_reward_keys = {
    "solved": args.solved_weight,           
    "reach_dist": args.reach_dist_weight,     
    "act_reg": args.act_weight,                 
    "pose": args.pose_weight,               
    "waist_pose": args.waist_pose_weight,   
    "drop": args.drop_weight,               
    "palm_handle_dist": args.palm_handle_dist_weight,  
    "tip_dist": args.tip_dist_weight,       
    "quat_align": args.quat_align_weight,   
    "target_pos_align": args.target_pos_align_weight, 
    "target_pos_align_YZ": args.target_pos_align_YZ_weight, 
    "hit_ball": args.hit_ball_weight,       
    "own_half": args.own_half_weight,       
    "opponent_half": args.opponent_half_weight, 
    "ball_target_reward": args.ball_target_pos_weight, 
    "paddle_x": args.paddle_x_weight,   
    "paddle_y": args.paddle_y_weight,   
    "paddle_z": args.paddle_z_weight,  
    "paddle_vel": args.paddle_vel_weight,   
    'open_hand': args.open_hand,            
    'pelvis_pos': args.pelvis_pos,                       
    'shoulder_pose': args.shoulder_pose,                 
    'hit_vel': args.hit_vel_weight,                             
    'x_hit_vel': args.x_hit_vel_weight,                         
    'y_hit_vel': args.y_hit_vel_weight,                         
    'z_hit_vel': args.z_hit_vel_weight,                         
    'pelvis_x_vel': args.pelvis_x_vel_weight,                        
}


env_config = {
    "env_name": args.env_name,
    "seed": args.seed,
    "weighted_reward_keys": weighted_reward_keys,
    "max_episode_steps": args.max_episode_steps,
    "drop_th": args.drop_th,
    "hit_time_window": args.hit_time_window,
    'ball_qvel': args.ball_qvel, 
    'paddle_mass_range': (args.paddle_mass_range_min, args.paddle_mass_range_max), 
    'ball_xyz_range': {'high':[args.ball_x_max, args.ball_y_max, args.ball_z_max], 'low':[args.ball_x_min, args.ball_y_min, args.ball_z_min]},
    'ball_friction_range': { 'high': [args.ball_frac_x_max, args.ball_frac_y_max, args.ball_frac_z_max], 'low': [args.ball_frac_x_min, args.ball_frac_y_min, args.ball_frac_z_min]},
}

model_config = dict(
    device=args.device,
    batch_size=args.batch_size, 
    n_steps=args.steps_per_env, 
    learning_rate=1e-05,
    n_epochs=args.n_epochs,
    gamma=args.gamma,
    gae_lambda=args.gae_lambda,
    use_sde=args.use_sde,
    ent_coef=args.ent_coef,
    max_grad_norm=args.max_grad_norm,
    sde_sample_freq=args.freq,
    policy_kwargs=dict(
        use_biosyn=args.use_biosyn,
        use_expln=args.use_expln,
        ortho_init=True,
        log_std_init=args.log_std_init,
        activation_fn=nn.ReLU,
        net_arch=dict(pi=args.network_arch, vf=args.network_arch),
        std_clip=(1e-3, 10),
        expln_eps=1e-6,
        full_std=False,
        std_reg=args.std_reg,
        sep_mlp=args.use_sep_mlp,
        sep_perturb=args.use_sep_perturb,
    ),
)
    
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)      
    os.makedirs(TENSORBOARD_LOG, exist_ok=True)
    shutil.copy(os.path.abspath(__file__), TENSORBOARD_LOG)
    shutil.copy(os.path.abspath(os.path.join(os.path.dirname(__file__), "src", "envs", "CustomtabletennisP2_v0.py")), TENSORBOARD_LOG)
    shutil.copy(os.path.abspath(os.path.join(os.path.dirname(__file__), "src", "envs", "CustomtabletennisP2_v1.py")), TENSORBOARD_LOG)
    shutil.copy(os.path.abspath(os.path.join(os.path.dirname(__file__), "src", "envs", "CustomtabletennisP2_v2.py")), TENSORBOARD_LOG)
    shutil.copy(os.path.abspath(os.path.join(os.path.dirname(__file__), "src", "envs", "CustomtabletennisP2Fore_v0.py")), TENSORBOARD_LOG)
    shutil.copy(os.path.abspath(os.path.join(os.path.dirname(__file__), "src", "envs", "CustomtabletennisP2Back_v0.py")), TENSORBOARD_LOG)
    shutil.copy(os.path.abspath(os.path.join(os.path.dirname(__file__), "src", "envs", "CustomtabletennisP2Out_v0.py")), TENSORBOARD_LOG)


    with open(os.path.join(TENSORBOARD_LOG, "args.json"), "w") as file: 
        json.dump(args.__dict__, file, indent=4, default=lambda _: "<not serializable>")

    envs = create_vec_env(env_config, 
                          num_envs=args.num_envs, 
                          load_path=load_path,
                          checkpoint_num=checkpoint,
                          tensorboard_log=TENSORBOARD_LOG,
                          seed=args.seed,
                          max_episode_steps=args.max_episode_steps)
    tensorboard_callback = TensorboardCallback(args.env_name, info_keywords=ENV_INFO["CustommyoChallengeTableTennisP2"])

    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_test_every,
        save_path=TENSORBOARD_LOG,
        save_vecnormalize=True,
        verbose=2,
    )

    callback_list = [
                    checkpoint_callback,
                    tensorboard_callback,
                    ]
    
    trainer = Trainer(
        use_recurrent = args.recurrent_ppo,
        envs=envs,
        seed = args.seed,
        env_config=env_config,
        load_model_path=model_path,
        log_dir=TENSORBOARD_LOG,
        model_config=model_config,
        callbacks=callback_list,
        timesteps=args.num_steps,
    )

    trainer.train()
    trainer.save()
