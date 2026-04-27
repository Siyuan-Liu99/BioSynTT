import os

ROOT_DIR = os.path.dirname(os.path.abspath(os.path.join(__file__, os.pardir)))
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATTERN = "rl_model_*_steps.zip"

def get_number(filename):
    return int(filename.split("_steps.zip")[0].split("_")[-1])


def get_MyoSuite_DIR():
    import myosuite
    myosuite_path = os.path.dirname(myosuite.__file__)
    return myosuite_path

MYOSUITE_DIR = get_MyoSuite_DIR()

ACT_KEY = "actuator_obs"
OBJ_KEY = "object_obs"
GOAL_KEY = "goal_obs"
POSITIONS_KEY = "positions"

PINGPONG_INFO_KEYS_P2 = {
    "pose",
    "waist_pose",     
    "alive",        
    "drop",       
    "palm_handle_dist",         
    "tip_dist", 
    "reach_dist",       
    "act_reg",    
    "sparse", 
    "solved",
    "done",
    "quat_align",
    "target_pos_align",
    "hit_ball", 
    "own_half",
    'open_hand',
    "opponent_half",
    "wrong_hit",
    "target_pos",
    "ball_target_reward",
    "paddle_x",
    "paddle_y",
    "paddle_z",
    "paddle_vel", 
    'pelvis_pos',
    'shoulder_pose',
    'hit_vel',
    'x_hit_vel',
    'y_hit_vel',
    'z_hit_vel',
    'pelvis_x_vel',
    'x_pos',
    'y_pos',
    'z_pos',
    'target_pos_align_YZ',
    'vel_x',
}

PINGPONG_INFO_KEYS = {
    "pose",
    "waist_pose",    
    # "arm_pose", 
    "alive",        
    "drop",       
    "palm_handle_dist",         
    "tip_dist", 
    "reach_dist",       
    "act_reg",    
    "sparse", 
    "solved",
    "done",
    "quat_align",
    "target_pos_align",
    "hit_ball", 
    "own_half",
    "opponent_half",
    "wrong_hit",
    "target_pos",
    "ball_target_reward",
    "paddle_x",
    "paddle_y",
    "paddle_z",
    "paddle_vel", 
}



ENV_INFO = {
    "CustommyoChallengeTableTennisP1": PINGPONG_INFO_KEYS,
    "CustommyoChallengeTableTennisP2": PINGPONG_INFO_KEYS_P2,
    "Pingpong": PINGPONG_INFO_KEYS, 
}
 