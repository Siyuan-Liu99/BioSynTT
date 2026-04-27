""" =================================================
# Copyright (c) MyoSuite Authors
Authors  :: Cheryl Wang (cheryl.wang.huiyi@gmail.com), Balint Hodossy (bkh16@ic.ac.uk), 
            Vikash Kumar (vikashplus@gmail.com), Vittorio Caggiano (caggiano@gmail.com), Guillaume Durandau (guillaume.durandau@mcgill.ca)
================================================= """

import collections
from typing import List
import enum

from dm_control.mujoco.wrapper import MjModel as dm_MjModel

import mujoco
import numpy as np
from myosuite.utils import gym
import h5py
import os
from scipy.spatial.transform import Rotation as R

from myosuite.envs.myo.base_v0 import BaseV0
from myosuite.utils.spec_processing import recursive_immobilize, recursive_remove_contacts, recursive_mirror
from myosuite.utils.quat_math import mat2euler, euler2quat, mat2quat, diffQuat, quat2euler
from src.planSub import plan_contact_hitter


MAX_TIME = 3.0

class TableTennisEnvV0(BaseV0):

    DEFAULT_OBS_KEYS = ['pelvis_pos', 'body_qpos', 'body_qvel', 'ball_pos', 
                        'ball_vel', 'paddle_pos', "paddle_vel", 'paddle_ori', 
                        'reach_err', "touching_info", 
                        'paddle_pos_target', 'paddle_ori_target',   
                        'paddle_pos_err','paddle_ori_err',          
                        'paddle_vel_target', 'paddle_vel_err',      
                        'pelvis_pos_target', 'pelvis_pos_err'       
                        ]
    DEFAULT_RWD_KEYS_AND_WEIGHTS = {
        "reach_dist": 1,
        "palm_dist": 1,
        "paddle_quat": 2,
        "act_reg": .5,
        'torso_up': 2,
        #"ref_qpos_err": 1,
        #"ref_qvel_err": .1,
        "sparse": 100,
        "solved": 1000,
        'done': -10
    }

    def __init__(self, model_path, obsd_model_path=None, seed=None, **kwargs):
        # Two step construction (init+setup) is required for pickling to work correctly.
        gym.utils.EzPickle.__init__(self, model_path, obsd_model_path, seed, **kwargs)
        preproc_kwargs = {"remove_body_collisions": kwargs.pop("remove_body_collisions", True),
                          "add_left_arm": kwargs.pop("add_left_arm", True)}
        spec: mujoco.MjSpec = mujoco.MjSpec.from_file(model_path)
        spec = self._preprocess_spec(spec, **preproc_kwargs)  # TODO: confirm this doesn't break pickling
        model_handle = dm_MjModel(spec.compile())
        super().__init__(model_path=model_handle, obsd_model_path=obsd_model_path, seed=seed, env_credits=self.MYO_CREDIT)
        self._setup(**kwargs)


    def _setup(self,
            frame_skip: int = 10,
            qpos_noise_range = None, # Noise in joint space for initialization
            obs_keys:list = DEFAULT_OBS_KEYS,
            ball_xyz_range = None,
            ball_qvel = None,
            ball_friction_range = None,
            paddle_mass_range = None,
            rally_count = 1,
            drop_th = 0.05,         
            hit_time_window = 0.03,  
            weighted_reward_keys:list = DEFAULT_RWD_KEYS_AND_WEIGHTS,
            **kwargs,
        ):
        self.ball_xyz_range = ball_xyz_range
        self.ball_qvel = ball_qvel
        self.qpos_noise_range = qpos_noise_range
        self.paddle_mass_range = paddle_mass_range
        self.ball_friction_range = ball_friction_range
        self.init_paddle_quat = R.from_euler('xyz', np.array([-0.3, 1.57, 0]), degrees = False).as_quat()[[3, 0, 1, 2]]
        self.contact_trajectory = []

        self.hit_occurred = False           
        self.eval_after_hit = False         
        self.angle_reward_given = False     
        self.drop_th = drop_th              
        self.hit_time_window = hit_time_window  

        
        self.paddle_pos_target = np.array([1.91  , 0.6677, 1.2373])
        self.paddle_ori_target = np.array([0.6994, -0.1057,  0.6989, -0.1056])
        self.paddle_vel_target = np.array([0.0, 0.0, 0.0])
        self.target_pelvis_pos = np.array([2.0, 0.0])
        self.target_shoulder_pos = np.array([0.1368, 0.14842, 0.70695, -0.7405, -0.343225, 0.805495]) 
        self.t_hit = 0.5
        self.id_info = IdInfo(self.sim.model)
        self.ball_dofadr = self.sim.model.body_dofadr[self.id_info.ball_bid]
        self.ball_posadr = self.sim.model.joint("pingpong_freejoint").qposadr[0]
        
        self._q_prep   = None
        self._q_hit    = None
        self._q_park   = None
 
        self._p_prep = None
        self._p_hit  = None
        self._p_park = None
        self._coeff_pre  = None
        self._coeff_post = None

        
        self.traj_ready = False
        self.traj_t0 = self.traj_thit = self.traj_tend = 0.0
        self.T_pre = self.T_post = 0.0
        self._coeff_pre = self._coeff_post = None
        self._p_prep = self._p_hit = self._p_park = np.zeros(3, dtype=float)
        self._q_prep = self._q_hit = self._q_park = np.array([1.,0.,0.,0.], dtype=float)
        self._v_hit = np.zeros(3, dtype=float)
        
        self.paddle_pos_target = np.array([1.91, 0.6677, 1.2373], dtype=float)
        self.paddle_ori_target = np.array([1.,0.,0.,0.], dtype=float)
        self.paddle_vel_target = np.zeros(3, dtype=float)
        self.target_pelvis_pos = np.array([2.0, 0.0], dtype=float)

        self.hit_time_window = 0.03
 
        super()._setup(obs_keys=obs_keys,
                    weighted_reward_keys=weighted_reward_keys,
                    frame_skip=frame_skip,
                    **kwargs,
        )

        self._mj_dt = float(self.sim.model.opt.timestep)     
        self._frame_skip = int(getattr(self, "frame_skip", frame_skip))  
        self._dt = self._mj_dt * self._frame_skip 

        keyFrame_id = 0
        self.init_qpos[:] = self.sim.model.key_qpos[keyFrame_id].copy()
        self.start_vel = np.array([[5.6, 1.6, 0.1] ]) #np.array([[5.5, 1, -2.8] ])
        self.init_qvel[self.ball_dofadr : self.ball_dofadr + 3] = self.start_vel
        self.rally_count = rally_count
        self.cur_rally = 0
        self._park_latched = False
        
        self.traj_T_pre   = 0.14   
        self.traj_T_post  = 0.1   
        self.traj_pre_back = 0.15  
        self.traj_pre_lift = 0.00  
        self.traj_post_fwd = 0.2   
        self.traj_post_lift= 0.00  

    def get_obs_dict(self, sim):
        obs_dict = {}
        obs_dict['time'] = np.array([sim.data.time])

        obs_dict['pelvis_pos'] = sim.data.site_xpos[self.sim.model.site_name2id("pelvis")]
        obs_dict["pelvis_vel"] = self.get_sensor_by_name(sim.model, sim.data, "pelvis_vel_sensor")

        obs_dict['body_qpos'] = sim.data.qpos[self.id_info.myo_joint_range].copy()
        obs_dict['body_qvel'] = sim.data.qvel[self.id_info.myo_dof_range].copy()

        obs_dict["ball_pos"] = sim.data.site_xpos[self.id_info.ball_sid]
        obs_dict["ball_vel"] = self.get_sensor_by_name(sim.model, sim.data, "pingpong_vel_sensor")

        obs_dict["paddle_pos"] = sim.data.site_xpos[self.id_info.paddle_sid]
        obs_dict["paddle_vel"] = self.get_sensor_by_name(sim.model, sim.data, "paddle_vel_sensor")
        obs_dict["paddle_ori"] = sim.data.body_xquat[self.id_info.paddle_bid]
        obs_dict['padde_ori_err'] = obs_dict["paddle_ori"] - self.init_paddle_quat

        obs_dict['reach_err'] = obs_dict['paddle_pos'] - obs_dict['ball_pos']

        obs_dict['palm_pos'] = self.sim.data.site_xpos[self.sim.model.site_name2id('S_grasp')]
        obs_dict['palm_err'] = obs_dict['palm_pos'] - obs_dict['paddle_pos']

        obs_dict["paddle_euler"] = quat2euler(obs_dict['paddle_ori'])   
        obs_dict['paddle_handle_pos'] = sim.data.site_xpos[self.id_info.paddle_handle_sid]                             
        obs_dict['paddle_handle_quat'] = mat2quat(sim.data.site_xmat[self.id_info.paddle_handle_sid].reshape(3,3))     
        obs_dict['reach_vel'] = obs_dict["ball_vel"] - obs_dict["paddle_vel"]     
        obs_dict['target_pos'] = sim.data.site_xpos[self.id_info.target_sid]      
        obs_dict['target_err'] = obs_dict['target_pos'] - obs_dict["ball_pos"]    
        obs_dict['relative_pos'] = obs_dict["ball_pos"] - obs_dict["pelvis_pos"]  
        obs_dict['tip0'] = sim.data.site_xpos[self.id_info.tip0_sid]  
        obs_dict['tip1'] = sim.data.site_xpos[self.id_info.tip1_sid]  
        obs_dict['tip2'] = sim.data.site_xpos[self.id_info.tip2_sid]  
        obs_dict['tip3'] = sim.data.site_xpos[self.id_info.tip3_sid]  
        obs_dict['tip4'] = sim.data.site_xpos[self.id_info.tip4_sid]  
        obs_dict['palm_handle_err'] = obs_dict['palm_pos'] - obs_dict['paddle_handle_pos']  
        
        tnow = float(obs_dict['time'][0])
        if self.traj_ready:
            p_t, v_t, q_t = self._sample_traj(tnow)

            self.paddle_pos_target = p_t
            self.paddle_ori_target = q_t
            if (tnow > self._thit - 2*self.hit_time_window) and (tnow < self._thit + self.hit_time_window):
                self.paddle_vel_target = v_t
            else:
                self.paddle_vel_target = np.array([0.0, 0.0, 0.0])

            obs_dict['paddle_pos_target'] = self.paddle_pos_target
            obs_dict['paddle_ori_target'] = self.paddle_ori_target
            obs_dict['paddle_vel_target'] = self.paddle_vel_target

            
            self._update_visual_target(self.paddle_pos_target, self.paddle_ori_target)
        else:
            obs_dict['paddle_pos_target'] = self.paddle_pos_target
            obs_dict['paddle_ori_target'] = self.paddle_ori_target
            obs_dict['paddle_vel_target'] = np.array([0.0, 0.0, 0.0])


        obs_dict['paddle_pos_err'] = obs_dict['paddle_pos'] - obs_dict['paddle_pos_target']
        obs_dict['paddle_ori_err'] = quat2euler(obs_dict['paddle_ori']) - quat2euler(obs_dict['paddle_ori_target'])
        obs_dict['pelvis_pos_target'] = self.target_pelvis_pos
        obs_dict['pelvis_pos_err'] = obs_dict['pelvis_pos'][:2] - self.target_pelvis_pos
        obs_dict['paddle_vel_err'] = obs_dict['paddle_vel'] - obs_dict['paddle_vel_target']
        this_model = sim.model
        this_data = sim.data

        touching_objects = set(get_ball_contact_labels(this_model, this_data, self.id_info))
        self.contact_trajectory.append(touching_objects)

        obs_vec = self._ball_label_to_obs(touching_objects)
        obs_dict["touching_info"] = obs_vec

        
        if not self.hit_occurred and obs_dict["touching_info"][0] >= 1:
            self.hit_occurred = True
            self.eval_after_hit = True 
            
        if sim.model.na>0:
            obs_dict['act'] = sim.data.act[:].copy()
        return obs_dict
    
    def get_reward_dict(self, obs_dict):
        reach_dist = np.abs(np.linalg.norm(self.obs_dict['reach_err'], axis=-1))
        palm_dist = np.abs(np.linalg.norm(self.obs_dict['palm_err'], axis=-1))
        act_mag = np.linalg.norm(self.obs_dict['act'], axis=-1)/self.sim.model.na if self.sim.model.na !=0 else 0
        ball_pos = obs_dict["ball_pos"][0][0] if obs_dict['ball_pos'].ndim == 3 else obs_dict['ball_pos']
        solved = evaluate_pingpong_trajectory(self.contact_trajectory) == None
        paddle_quat_err = np.linalg.norm(obs_dict['padde_ori_err'], axis=-1)
        torso_err = abs(self.sim.data.qpos[self.sim.model.jnt_qposadr[self.sim.model.joint_name2id('flex_extension')]])
        paddle_touch = obs_dict['touching_info'][0][0] if obs_dict['touching_info'].ndim == 3 else obs_dict['touching_info']
        #=========== for the baseline, we provide an h5 file in which you could perform simple imitation learning ===========
        #======== uncomment to load the files and rewards =======================
        #qpos_ref, qvel_ref, qpos_err, qvel_err = self.ref_traj()()
        #ref_qpos_err = np.linalg.norm(qpos_err)
        #ref_qvel_err = np.linalg.norm(qvel_err)
        
        
        body_no_hand_qpos = obs_dict['body_qpos'][0][0][:38]     
        body_no_hand_qpos_target = self.init_qpos[:38]      
        no_hand_pose_err = body_no_hand_qpos - body_no_hand_qpos_target     
        qpos_dist = np.sum(np.abs(no_hand_pose_err), axis=-1)
        
        waist_qpos = obs_dict['body_qpos'][0][0][2:20]  
        waist_qpos_target = self.init_qpos[2:20]
        waist_pose_err = waist_qpos - waist_qpos_target  
        waist_qpos_dist = np.sum(np.abs(waist_pose_err), axis=-1)
        
        
        shoulder_qpos = obs_dict['body_qpos'][0][0][29:35]  
        shoulder_qpos_err = shoulder_qpos - self.target_shoulder_pos  
        if quat2euler(self.paddle_ori_target)[1] < 0:   
            shoulder_qpos_dist = np.sum(np.abs(shoulder_qpos_err), axis=-1)
        else:   
            shoulder_qpos_dist = np.array([0.0])   

        
        palm_handle_dist = np.abs(np.linalg.norm(self.obs_dict['palm_handle_err'], axis=-1))
        drop = palm_handle_dist > self.drop_th
        
        min_app = 0
        for ii in range(5):
           min_app += np.abs(np.linalg.norm(obs_dict['tip'+str(ii)] - obs_dict['paddle_handle_pos'], axis=-1))
        
        quat_diff = diffQuat(obs_dict['paddle_ori'][0][0], self.paddle_ori_target)
        quat_norm = np.linalg.norm(quat_diff[1:])
        quat_pose_align_reward = np.exp(-5 * (2.0 * quat_norm))
        
        
        dist_to_target = np.linalg.norm(obs_dict['paddle_pos'] - self.paddle_pos_target)
        strike_pos_reward = np.exp(-5 * dist_to_target)
        
        dist_to_target_at_YZ = np.linalg.norm((obs_dict['paddle_pos'] - self.paddle_pos_target)[0][0][1:])
        strike_pos_reward_YZ = np.exp(-5 * dist_to_target_at_YZ)

        weight = np.exp(-1 * reach_dist)   
        
        pos_x_diff = np.abs(obs_dict['paddle_pos'][0][0][0] - self.paddle_pos_target[0])
        x_pos_alignment = np.exp(-1 * pos_x_diff)
        
        pos_y_diff = np.abs(obs_dict['paddle_pos'][0][0][1] - self.paddle_pos_target[1])
        y_pos_alignment = np.exp(-1 * pos_y_diff)
        
        pos_z_diff = np.abs(obs_dict['paddle_pos'][0][0][2] - self.paddle_pos_target[2])
        z_pos_alignment = np.exp(-1 * pos_z_diff)

        
        if obs_dict['time'][0][0] > self.t_hit - 0.1 and obs_dict['time'][0][0] < self.t_hit + 0.1:
            # x_pos_reward = (x_pos_alignment * weight).reshape(1, 1)
            # z_pos_reward = (z_pos_alignment * weight).reshape(1, 1)
            # y_pos_reward = (y_pos_alignment * weight).reshape(1, 1)
            x_pos_reward = x_pos_alignment.reshape(1, 1)
            z_pos_reward = z_pos_alignment.reshape(1, 1)
            y_pos_reward = y_pos_alignment.reshape(1, 1)
        else:
            x_pos_reward = np.array([[0.0]])
            y_pos_reward = np.array([[0.0]])
            z_pos_reward = np.array([[0.0]])

        
        hit_reward = np.array([[1.0 if obs_dict["touching_info"][0][0][0] > 0 else 0.0]])
        
        own_half_reward = np.array([[1.0 if obs_dict["touching_info"][0][0][1] > 0 else 0.0]])
        
        opponent_half_reward = np.array([[1.0 if obs_dict["touching_info"][0][0][2] > 0 else 0.0]])
        
        wrong_hit_punishment = np.array([[-1.0 if obs_dict["touching_info"][0][0][3] > 0 else 0.0]])

        
        target_pos = np.array([[0.0]])
        if self.hit_occurred and obs_dict["touching_info"][0][0][2] > 0:  
            dist_to_target = np.linalg.norm(obs_dict["ball_pos"] - obs_dict['target_pos'])
            target_pos = np.exp(-5 * dist_to_target)  
        
        
        ball_target_err = np.linalg.norm(obs_dict['target_err'], axis=-1)
        ball_target_reward = np.exp(-5 * ball_target_err).reshape(1, 1) 
        paddle_ori_target_euler = quat2euler(self.paddle_ori_target)
        
        paddle_x_diff = np.abs(obs_dict['paddle_euler'][0][0][0] - paddle_ori_target_euler[0])
        x_alignment = np.exp(-1 * paddle_x_diff)      
        x_weight = np.exp(-1 * reach_dist)          
        
        paddle_y_diff = np.abs(obs_dict['paddle_euler'][0][0][1] - paddle_ori_target_euler[1])
        y_alignment = np.exp(-1 * paddle_y_diff)
        y_weight = np.exp(-1 * reach_dist) 
        
        paddle_z_diff = np.abs(obs_dict['paddle_euler'][0][0][2] - paddle_ori_target_euler[2])
        z_alignment = np.exp(-1 * paddle_z_diff)
        z_weight = np.exp(-1 * reach_dist) 

        
        if obs_dict['time'][0][0] > self.t_hit - 0.1 and obs_dict['time'][0][0] < self.t_hit + 0.1:
            # paddle_x_reward = (x_alignment * x_weight).reshape(1, 1)
            # paddle_y_reward = (y_alignment * y_weight).reshape(1, 1)
            # paddle_z_reward = (z_alignment * z_weight).reshape(1, 1)
            paddle_x_reward = x_alignment.reshape(1, 1)
            paddle_y_reward = y_alignment.reshape(1, 1)
            paddle_z_reward = z_alignment.reshape(1, 1)
        else:
            paddle_x_reward = np.array([[0.0]])
            paddle_y_reward = np.array([[0.0]])
            paddle_z_reward = np.array([[0.0]])

        
        if obs_dict['time'][0][0] > 0.2:
            paddle_vel = -10 * np.linalg.norm(obs_dict['paddle_vel'][0][0])
        else:
            paddle_vel = np.array([[0.0]])
        #open hand
        max_app = 0 
        for ii in range(5):
           max_app += np.abs(np.linalg.norm(obs_dict['tip'+str(ii)] - obs_dict['palm_pos'], axis=-1))
        
        pelvis_pos_err = np.linalg.norm(obs_dict['pelvis_pos_err'], axis=-1)
        pelvis_pos_reward = np.exp(-5 * pelvis_pos_err).reshape(1, 1)

        
        
        reach_weight = np.exp(-1 * reach_dist)  

        hit_vel_err = np.linalg.norm(obs_dict['paddle_vel'] - obs_dict['paddle_vel_target'])
        hit_vel_reward = (np.exp(-1 * hit_vel_err) * reach_weight).reshape(1, 1)

        
        x_hit_vel_err = np.abs(obs_dict['paddle_vel'][0][0][0] - obs_dict['paddle_vel_target'][0][0][0])
        y_hit_vel_err = np.abs(obs_dict['paddle_vel'][0][0][1] - obs_dict['paddle_vel_target'][0][0][1])
        z_hit_vel_err = np.abs(obs_dict['paddle_vel'][0][0][2] - obs_dict['paddle_vel_target'][0][0][2])

        
        if obs_dict['time'][0][0] > self.t_hit - 0.1 and obs_dict['time'][0][0] < self.t_hit + 0.1: 
            # x_hit_vel_reward = (np.exp(-1 * x_hit_vel_err) * reach_weight).reshape(1, 1)
            # y_hit_vel_reward = (np.exp(-1 * y_hit_vel_err) * reach_weight).reshape(1, 1)
            # z_hit_vel_reward = (np.exp(-1 * z_hit_vel_err) * reach_weight).reshape(1, 1)
            x_hit_vel_reward = np.exp(-1 * x_hit_vel_err).reshape(1, 1)
            y_hit_vel_reward = np.exp(-1 * y_hit_vel_err).reshape(1, 1)
            z_hit_vel_reward = np.exp(-1 * z_hit_vel_err).reshape(1, 1)
        else:
            x_hit_vel_reward = np.array([[0.0]])
            y_hit_vel_reward = np.array([[0.0]])
            z_hit_vel_reward = np.array([[0.0]])

        
        if obs_dict['time'][0][0] > self.t_hit - 0.1:
            pelvis_x_vel = obs_dict['pelvis_vel'][0][0][0]
            pelvis_x_vel_err = np.abs(pelvis_x_vel - self.paddle_vel_target[0])
            pelvis_x_vel_reward = np.exp(-1 * pelvis_x_vel_err).reshape(1, 1)
        else:
            pelvis_x_vel_reward = np.array([[0.0]])

        if reach_dist < 0.15 and obs_dict['time'][0][0] < self.t_hit + 0.05: 
            vel_x = - obs_dict['paddle_vel'][0][0][0].reshape(1, 1)
            if reach_dist < 0.05:
                vel_x += - obs_dict['paddle_vel'][0][0][0].reshape(1, 1)
        else:
            vel_x = np.array([[0.0]])

        rwd_dict = collections.OrderedDict(( 
            ('pose', 1.*np.exp(- 2 * qpos_dist).reshape(1, 1)),         
            ('waist_pose', 1.*np.exp(- 2 * waist_qpos_dist).reshape(1, 1)),  
            ('shoulder_pose', 1.*np.exp(- 2 * shoulder_qpos_dist).reshape(1, 1)),  
            ("alive", np.array([[not drop]]).reshape(1, 1)),
            ("drop", -1. * np.array([[drop]]).reshape(1, 1)),                     
            ('palm_handle_dist', np.exp(-5 * palm_handle_dist).reshape(1, 1)),    
            ("tip_dist", np.exp(-min_app).reshape(1, 1)),                         
            ('quat_align', quat_pose_align_reward.reshape(1, 1)),                 
            ('target_pos_align', strike_pos_reward.reshape(1, 1)),                
            ('target_pos_align_YZ', strike_pos_reward_YZ.reshape(1, 1)),          
            ('x_pos', x_pos_reward.reshape(1, 1)),                               
            ('y_pos', y_pos_reward.reshape(1, 1)),                               
            ('z_pos', z_pos_reward.reshape(1, 1)),                               
            ('hit_ball', hit_reward.reshape(1, 1)),                               
            ('own_half', own_half_reward.reshape(1, 1)),                          
            ('opponent_half', opponent_half_reward.reshape(1, 1)),                
            ('wrong_hit', wrong_hit_punishment.reshape(1, 1)),         
            ('target_pos', target_pos.reshape(1, 1)),           
            ('ball_target_reward', ball_target_reward.reshape(1, 1)),  
            ('paddle_x', paddle_x_reward.reshape(1, 1)),       
            ('paddle_y', paddle_y_reward.reshape(1, 1)),       
            ('paddle_z', paddle_z_reward.reshape(1, 1)),       
            ('paddle_vel', paddle_vel.reshape(1, 1)),             
            ('open_hand', -np.exp(-5 * max_app).reshape(1, 1)),   
            ('pelvis_pos', pelvis_pos_reward.reshape(1, 1)),       
            ('hit_vel', hit_vel_reward.reshape(1, 1)),             
            ('x_hit_vel', x_hit_vel_reward.reshape(1, 1)),         
            ('y_hit_vel', y_hit_vel_reward.reshape(1, 1)),         
            ('z_hit_vel', z_hit_vel_reward.reshape(1, 1)),         
            ('pelvis_x_vel', pelvis_x_vel_reward.reshape(1, 1)),   
            ('vel_x', vel_x.reshape(1, 1)),                       
           ##########################################################################################
            # Optional Keys
            ('reach_dist', np.exp(-1. * reach_dist).reshape(1, 1)),
            ('palm_dist', np.exp(-5. * palm_dist).reshape(1, 1)),
            ('paddle_quat', np.exp(- 5 * paddle_quat_err).reshape(1, 1)),
            ('torso_up', np.exp(-5 * torso_err).reshape(1, 1)),
            #('ref_qpos_err', -1 * ref_qpos_err), use these for your imitation learning script
            #('ref_qvel_err', -1 * ref_qvel_err),
            # Must keys
            ('act_reg', -1.*act_mag.reshape(1, 1)),
            ('sparse', (paddle_touch[0] == 1).reshape(1, 1)), #paddle_touching
            ('solved', np.array([[solved]]).reshape(1, 1)),
            # ('done', np.array([[self._get_done(ball_pos[-1], solved)]])),
            ('done', np.array([[False]]).reshape(1, 1)),   
        ))

        rwd_dict['dense'] = sum(float(wt) * float(np.array(rwd_dict[key]).squeeze())
                            for key, wt in self.rwd_keys_wt.items()
                                )

        if rwd_dict['done']:
            self.cur_rally += 1
        if rwd_dict['done'] and self.cur_rally < self.rally_count:
            rwd_dict['done'] = False
            self.obs_dict['time'] = 0
            self.sim.data.time = 0
            self.contact_trajectory = []
            self.relaunch_ball()
 
        return rwd_dict
    
    def ref_traj(self, traj_path= r"your_h5.h5"):
        """
        Returns a function that provides reference (qpos, qvel) and their errors.
        After the end of the reference trajectory, errors are zero and the agent is unconstrained.
        """
        if not hasattr(self, "_ref_traj_cache"):
            if not os.path.isfile(traj_path):
                raise FileNotFoundError(f"Trajectory file not found: {traj_path}")

            with h5py.File(traj_path, 'r') as f:
                qpos_ref = np.array(f['qpos'])  # shape (T, nq)
                qvel_ref = np.array(f['qvel'])  # shape (T, nv)

            self._ref_dt = self.sim.model.opt.timestep
            self._ref_traj_cache = {
                "qpos": qpos_ref,
                "qvel": qvel_ref,
                "T": len(qpos_ref),
                "nq": qpos_ref.shape[1],
                "nv": qvel_ref.shape[1],
            }

        def _get_ref():
            t = self.sim.data.time
            idx = int(t // self._ref_dt)

            if idx < self._ref_traj_cache["T"]:
                qpos_ref = self._ref_traj_cache["qpos"][idx]
                qvel_ref = self._ref_traj_cache["qvel"][idx]
                qpos_err = qpos_ref - self.sim.data.qpos
                qvel_err = qvel_ref - self.sim.data.qvel
            else:
                nq = self._ref_traj_cache["nq"]
                nv = self._ref_traj_cache["nv"]
                qpos_ref = np.zeros(nq)
                qvel_ref = np.zeros(nv)
                qpos_err = np.zeros(nq)
                qvel_err = np.zeros(nv)

            return qpos_ref, qvel_ref, qpos_err, qvel_err

        return _get_ref

    def _get_done(self, z, solved):
        if self.obs_dict['time'] > MAX_TIME:
            return 1
        elif z < 0.3:
            self.obs_dict['time'] = MAX_TIME
            return 1
        elif solved:
            return 1
        elif evaluate_pingpong_trajectory(self.contact_trajectory) in [0, 2, 3]:
            return 1
        return 0

    def _ball_label_to_obs(self, touching_body):
        # Function to convert touching body set to a binary observation vector
        # order follows the definition in enum class
        obs_vec = np.array([0, 0, 0, 0, 0, 0])

        for i in touching_body:
            if i == PingpongContactLabels.PADDLE:
                obs_vec[0] += 1
            elif i == PingpongContactLabels.OWN:
                obs_vec[1] += 1
            elif i == PingpongContactLabels.OPPONENT:
                obs_vec[2] += 1
            elif i == PingpongContactLabels.NET:
                obs_vec[3] += 1
            elif i == PingpongContactLabels.GROUND:
                obs_vec[4] += 1
            else:
                obs_vec[5] += 1
        return obs_vec


    def get_metrics(self, paths, successful_steps=1):
        """
        Evaluate paths and report metrics
        """
        num_success = 0
        num_paths = len(paths)

        # average sucess over entire env horizon
        for path in paths:
            # record success if solved for provided successful_steps
            if np.sum(path['env_infos']['rwd_dict']['solved'] * 1.0) >= successful_steps:
                num_success += 1
        score = num_success/num_paths

        # average activations over entire trajectory (can be shorter than horizon, if done) realized
        effort = -1.0*np.mean([np.mean(p['env_infos']['rwd_dict']['act_reg']) for p in paths])

        metrics = {
            'score': score,
            'effort':effort,
            }
        return metrics
    
    def get_sensor_by_name(self, model, data, name):
        sensor_id = model.sensor_name2id(name)
        start = model.sensor_adr[sensor_id]
        dim = model.sensor_dim[sensor_id]
        return data.sensordata[start:start+dim]

    
    @staticmethod
    def _minjerk_s(tau):
        # tau in [0,1]
        tau = np.clip(tau, 0.0, 1.0)
        return (10*tau**3 - 15*tau**4 + 6*tau**5)
    @staticmethod

    def _evaluate_quintic(coeff, t, t0, T):
        # coeff: 6, t: scalar
        tau = (t - t0)
        tau = np.clip(tau, 0.0, T)
        a0,a1,a2,a3,a4,a5 = coeff
        p = (((a5*tau + a4)*tau + a3)*tau + a2)*tau*tau + a1*tau + a0
        v = ((5*a5*tau + 4*a4)*tau + 3*a3)*tau*tau + 2*a2*tau + a1
        a = ((20*a5*tau + 12*a4)*tau + 6*a3)*tau + 2*a2
        return p, v, a
    
    
    @staticmethod
    def _quintic_coeff_1d(p0, v0, a0, p1, v1, a1, T):
        
        T2, T3, T4, T5 = T*T, T*T*T, T*T*T*T, T*T*T*T*T
        a0c = p0
        a1c = v0
        a2c = 0.5*a0
        c0 = p1 - (p0 + v0*T + 0.5*a0*T2)
        c1 = v1 - (v0 + a0*T)
        c2 = a1 - a0
        M = np.array([
            [  10.0,  -4.0*T,    0.5*T2],
            [ -15.0,   7.0*T,   -1.0*T2],
            [   6.0,  -3.0*T,    0.5*T2],
        ]) / T3
        a3c, a4c, a5c = M @ np.array([c0, c1, c2], dtype=float)
        return np.array([a0c, a1c, a2c, a3c, a4c, a5c], dtype=float)

    @staticmethod
    def _quintic_coeff_1d(p0, v0, a0, p1, v1, a1, T):
        T = float(T)
        a0c = p0
        a1c = v0
        a2c = 0.5 * a0
        b = np.array([
            p1 - (p0 + v0*T + 0.5*a0*T**2),
            v1 - (v0 + a0*T),
            a1 - a0
        ], dtype=float)
        A = np.array([
            [T**3,     T**4,      T**5],     
            [3*T**2,   4*T**3,    5*T**4],   
            [6*T,     12*T**2,   20*T**3],   
        ], dtype=float)
        a3c, a4c, a5c = np.linalg.solve(A, b)
        return np.array([a0c, a1c, a2c, a3c, a4c, a5c], dtype=float)


    @staticmethod
    def _quat_normalize(qwxyz):
        q = np.asarray(wxyz := qwxyz, float)
        return q / (np.linalg.norm(q) + 1e-12)

    @staticmethod
    def _quat_slerp(q0_wxyz, q1_wxyz, s):
        # s in [0,1]; quats in [w,x,y,z]
        q0 = TableTennisEnvV0._quat_normalize(q0_wxyz)
        q1 = TableTennisEnvV0._quat_normalize(q1_wxyz)
        dot = float(np.dot(q0, q1))
        if dot < 0.0:
            q1 = -q1
            dot = -dot
        if dot > 0.9995:
            q = q0 + s*(q1 - q0)
            return TableTennisEnvV0._quat_normalize(q)
        theta = np.arccos(np.clip(dot, -1.0, 1.0))
        sin_th = np.sin(theta)
        q = (np.sin((1.0 - s)*theta)/sin_th)*q0 + (np.sin(s*theta)/sin_th)*q1
        return TableTennisEnvV0._quat_normalize(q)

    def _build_traj(self, p_hit, q_hit, v_hit, t_hit):
        
        t_build = float(self.sim.data.time)

        
        thit_rel = np.round(float(t_hit) / self._dt) * self._dt
        thit_rel = max(thit_rel, self._dt)  

        
        u = np.asarray(v_hit, float)
        if np.linalg.norm(u) < 1e-9:
            u = np.array([1.0, 0.0, 0.0])
        u /= (np.linalg.norm(u) + 1e-12)

        p_hit = np.asarray(p_hit, float)
        q_hit = np.asarray(q_hit, float)

        p_prep = p_hit - self.traj_pre_back * u + np.array([0.0, 0.0, self.traj_pre_lift])
        p_park = p_hit + self.traj_post_fwd * u + np.array([0.0, 0.0, self.traj_post_lift])
        q_prep = q_hit.copy()
        q_park = q_hit.copy()

        
        T_pre_des = min(self.traj_T_pre, max(thit_rel - 0.02, 0.06))
        t0_rel    = thit_rel - T_pre_des
        t0_rel    = np.round(t0_rel / self._dt) * self._dt   
        T_pre     = max(thit_rel - t0_rel, self._dt)         

        T_post    = float(self.traj_T_post)
        tend_rel  = thit_rel + T_post

        
        def coeff3(p0, v0, a0, p1, v1, a1, T):
            c = np.zeros((3, 6), float)
            for k in range(3):
                c[k] = self._quintic_coeff_1d(p0[k], v0[k], a0[k], p1[k], v1[k], a1[k], T)
            return c
        coeff_pre  = coeff3(p_prep, np.zeros(3), np.zeros(3), p_hit,  v_hit,       np.zeros(3), T_pre)
        coeff_post = coeff3(p_hit,  v_hit,       np.zeros(3), p_park, np.zeros(3), np.zeros(3), T_post)

        
        self._traj_ready = True
        self._t0   = t_build + t0_rel
        self._thit = t_build + thit_rel
        self._tend = t_build + tend_rel
        self._T_pre, self._T_post = T_pre, T_post
        self._coeff_pre, self._coeff_post = coeff_pre, coeff_post
        self._p_prep, self._p_hit, self._p_park = p_prep, p_hit, p_park
        self._q_prep, self._q_hit, self._q_park = q_prep, q_hit, q_park
        self._v_at_hit = np.array([
            self._evaluate_quintic(self._coeff_pre[k], self._thit, self._t0, self._T_pre)[1]
            for k in range(3)
        ])
        
        self.traj_ready = True
        self.traj_t0, self.traj_thit, self.traj_tend = self._t0, self._thit, self._tend
        self.T_pre, self.T_post = self._T_pre, self._T_post

    def _sample_traj(self, tnow):
        
        if abs(tnow - self._thit) <= 0.5 * self._dt:
            return self._p_hit.copy(), self._v_at_hit.copy(), self._q_hit.copy()
        eps = 1e-9
        if tnow < self._t0 - 1e-6:
            return self._p_prep.copy(), np.zeros(3), self._q_prep.copy()
        if tnow <= self._thit + eps:
            p = np.zeros(3); v = np.zeros(3)
            for k in range(3):
                p[k], v[k], _ = self._evaluate_quintic(self._coeff_pre[k], tnow, self._t0, self._T_pre)
            s = self._minjerk_s((tnow - self._t0) / max(self._T_pre, 1e-9))
            q = self._quat_slerp(self._q_prep, self._q_hit, s)
            return p, v, q
        if tnow <= self._tend + eps:
            p = np.zeros(3); v = np.zeros(3)
            for k in range(3):
                p[k], v[k], _ = self._evaluate_quintic(self._coeff_post[k], tnow, self._thit, self._T_post)
            s = self._minjerk_s((tnow - self._thit) / max(self._T_post, 1e-9))
            q = self._quat_slerp(self._q_hit, self._q_park, s)
            return p, v, q
        return self._p_park.copy(), np.zeros(3), self._q_park.copy()


    def reset(self, reset_qpos=None, reset_qvel=None, **kwargs):
        #self.sim.model.body_pos[self.object_bid] = self.np_random.uniform(**self.target_xyz_range)
        #self.sim.model.body_quat[self.object_bid] = euler2quat(self.np_random.uniform(**self.target_rxryrz_range))
        self._park_latched = False
        self.hit_occurred = False
        self.eval_after_hit = False
        self.angle_reward_given = False
        self._park_latched = False  
        self.contact_trajectory = []
        self.init_qpos[:] = self.sim.model.key_qpos[0].copy()

        # the mass of the paddle slightly changes 
        if self.paddle_mass_range:
            self.sim.model.body_mass[self.id_info.paddle_bid] = self.np_random.uniform(
                *self.paddle_mass_range) 

        # friction of the ball changes 
        if self.ball_friction_range:
            self.sim.model.geom_friction[self.id_info.ball_gid] = self.np_random.uniform(**self.ball_friction_range)

        if self.ball_xyz_range is not None:
            ball_pos = self.np_random.uniform(**self.ball_xyz_range)
            self.sim.model.body_pos[self.id_info.ball_bid] = ball_pos
            self.init_qpos[self.ball_posadr : self.ball_posadr + 3] = ball_pos
        
        if self.qpos_noise_range is not None:
            joint_ranges = self.sim.model.jnt_range[:, 1] - self.sim.model.jnt_range[:, 0]
            noise_fraction = self.np_random.uniform(**self.qpos_noise_range, size=joint_ranges.shape)

            reset_qpos_local = self.init_qpos.copy()

            # apply noise to all but the last two joints for paddle and pingpong
            for j, adr in enumerate(self.sim.model.jnt_qposadr[:-2]):
                reset_qpos_local[adr] += noise_fraction[j] * joint_ranges[j]

                reset_qpos_local[adr] = np.clip(
                    reset_qpos_local[adr],
                    self.sim.model.jnt_range[j, 0],
                    self.sim.model.jnt_range[j, 1],
                )
        else:
            reset_qpos_local = reset_qpos if reset_qpos is not None else self.init_qpos

        if self.ball_qvel:            
            v_bounds = self.cal_ball_qvel(ball_pos)
            v_low, v_high = v_bounds[1], v_bounds[0]
            ball_vel = self.np_random.uniform(low=v_low, high=v_high)
            self.init_qvel[self.ball_dofadr : self.ball_dofadr + 3] = ball_vel
        obs = super().reset(reset_qpos=reset_qpos_local, reset_qvel=self.init_qvel,**kwargs)

        
        ball_pos = self.sim.data.site_xpos[self.id_info.ball_sid]
        ball_vel = self.get_sensor_by_name(self.sim.model, self.sim.data, "pingpong_vel_sensor")
        target_pos, target_quat, v_racket, target_pelvis, u, aux, t_hit, is_forehand = plan_contact_hitter(
                                                                                                ball_pos, ball_vel 
                                                                                            )
        self.paddle_pos_target = target_pos
        self.paddle_ori_target = target_quat
        self.paddle_vel_target = v_racket
        self.target_pelvis_pos = target_pelvis

        
        p_hit = np.asarray(target_pos, float).copy()
        q_hit = np.asarray(target_quat, float).copy()
        v_hit = np.asarray(v_racket, float).copy()

        
        self._build_traj(p_hit, q_hit, v_hit, t_hit)

        
        self.paddle_pos_target = self._p_prep.copy()
        self.paddle_ori_target = self._q_prep.copy()
        self.paddle_vel_target = np.zeros(3)
        self._update_visual_target(self.paddle_pos_target, self.paddle_ori_target)

        
        self.t_hit = self._thit

        self.cur_rally = 0
        return obs
                
    def _update_visual_target(self, pos, quat):
        """优先设置 freejoint 的 qpos；没有就退回写 model.body_pos/quat。"""
        try:
            jid = self.sim.model.joint_name2id('paddle_target_freejoint')
            adr = self.sim.model.jnt_qposadr[jid]
            self.sim.data.qpos[adr:adr+3]   = np.asarray(pos, float)
            self.sim.data.qpos[adr+3:adr+7] = np.asarray(quat, float)
        except Exception:
            try:
                bid = self.sim.model.body_name2id('paddle_target')
                self.sim.model.body_pos[bid]  = np.asarray(pos,  self.sim.model.body_pos.dtype)
                self.sim.model.body_quat[bid] = np.asarray(quat, self.sim.model.body_quat.dtype)
            except Exception:
                pass
        try:
            self.sim.forward()
        except Exception:
            pass

    def cal_ball_qvel(self, ball_qpos):
        """
        Returns a range of velocity for the given ball_qpos
        The calculated qvel will make sure the table tennis lands on the model's side of the table
        """
        table_upper = [1.35, 0.70, 0.785] #set the position's range on the model's side of the table
        table_lower = [0.5, -0.60, 0.785]
        gravity = 9.81
        v_z = self.np_random.uniform(*(-0.1, 0.1))

        a = -0.5 * gravity
        b = v_z
        c = ball_qpos[2] - table_upper[2]

        discriminant = b**2 - 4 * a * c
        t = (-b - discriminant**0.5) / (2 * a)

        if discriminant < 0:
            raise ValueError(f"No real t: z0={ball_qpos[2]}, z_target={table_upper[2]}, v_z_init={v_z}")

        v_upper = [(table_upper[i] - ball_qpos[i]) / t for i in range(2)]
        v_lower = [(table_lower[i] - ball_qpos[i]) / t for i in range(2)]

        return [
            [v_upper[0], v_upper[1], v_z],
            [v_lower[0], v_lower[1], v_z]
        ]

    def relaunch_ball(self):

        ball_pos = self.init_qpos[self.ball_posadr: self.ball_dofadr + 3]
        ball_vel = self.init_qvel[self.ball_dofadr: self.ball_dofadr + 6]  # 6 dof to reset spin
        if self.ball_xyz_range is not None:
            ball_pos = self.np_random.uniform(**self.ball_xyz_range)
            self.sim.model.body_pos[self.id_info.ball_bid] = ball_pos
            self.init_qpos[self.ball_posadr: self.ball_posadr + 3] = ball_pos

        if self.ball_qvel:
            v_bounds = self.cal_ball_qvel(ball_pos)
            v_low, v_high = v_bounds[1], v_bounds[0]
            ball_vel[:3] = self.np_random.uniform(low=v_low, high=v_high)
            self.init_qvel[self.ball_dofadr: self.ball_dofadr + 3] = ball_vel[:3]
        self.sim.data.qpos[self.ball_posadr: self.ball_posadr + 3] = ball_pos
        self.sim.data.qvel[self.ball_dofadr: self.ball_dofadr + 6] = ball_vel

    def step(self, a, **kwargs):
        if any(~np.isfinite(a)):
            print(a)
        # We unnormalize robotic actuators of the "locomotion", muscle ones are handled in the parent implementation
        processed_controls = a.copy()
        if self.normalize_act:
            robotic_act_ind = self.sim.model.actuator_dyntype != mujoco.mjtDyn.mjDYN_MUSCLE
            processed_controls[robotic_act_ind] = (np.mean(self.sim.model.actuator_ctrlrange[robotic_act_ind], axis=-1)
                                                   + processed_controls[robotic_act_ind]
                                                   * (self.sim.model.actuator_ctrlrange[robotic_act_ind, 1]
                                                      - self.sim.model.actuator_ctrlrange[robotic_act_ind, 0]) / 2.0)
        obs, reward, done, terminal, info = super().step(processed_controls, **kwargs)
        obs = np.nan_to_num(obs)
        info.update(info.get("rwd_dict"))
        return obs, reward, done, terminal, info

    def _preprocess_spec(self,
                         spec,
                         remove_body_collisions=True,
                         add_left_arm=True):
        # We'll process the string path to:
        # - add contralateral limb
        # - immobilize leg
        # - optionally alter physics
        # - we could attach the paddle at this point too
        # and compile it to a (wrapped) model - the SimScene can now take that as an input

        for paddle_b in spec.bodies:
            if "paddle" in paddle_b.name and paddle_b.parent != spec.worldbody:
                import warnings
                warnings.warn("A paddle was found that was not a free body. Confirm this is intended.")
        for s in spec.sensors:
            if "pingpong" not in s.name and "paddle" not in s.name and "pelvis" not in s.name:
                s.delete()
        temp_model = spec.compile()

        removed_ids = recursive_immobilize(spec, temp_model, spec.body("femur_l"), remove_eqs=True)
        removed_ids.extend(recursive_immobilize(spec, temp_model, spec.body("femur_r"), remove_eqs=True))

        for key in spec.keys:
            key.qpos = [j for i, j in enumerate(key.qpos) if i not in removed_ids]

        if remove_body_collisions:
            recursive_remove_contacts(spec.body("full_body"), return_condition=lambda b: "radius" in b.name)

        if add_left_arm:
            torso = spec.body("torso")

            spec_copy: mujoco.MjSpec = spec.copy()
            attachment_frame = torso.add_frame(quat=[0.5, 0.5, -0.5, 0.5],
                                               pos=[0.05, 0.373, -0.04])
            [k.delete() for k in spec_copy.keys]
            [t.delete() for t in spec_copy.textures]
            [m.delete() for m in spec_copy.materials]
            [t.delete() for t in spec_copy.tendons]
            [a.delete() for a in spec_copy.actuators]
            [e.delete() for e in spec_copy.equalities]
            [s.delete() for s in spec_copy.sensors]
            [c.delete() for c in spec_copy.cameras]
            recursive_immobilize(spec, temp_model, spec_copy.worldbody)
            recursive_remove_contacts(spec_copy.worldbody, return_condition=None)

            meshes_to_mirror = set()

            recursive_mirror(meshes_to_mirror, spec_copy, spec_copy.body("clavicle"))
            for mesh in spec_copy.meshes:
                if mesh.name in meshes_to_mirror:
                    mesh.name += "_mirrored"
                    mesh.scale[1] *= -1
                else:
                    mesh.delete()

            attachment_frame.attach_body(spec_copy.body("clavicle_mirrored"))
            spec.body("ulna_mirrored").quat =[0.546, 0, 0, -0.838]
            spec.body("humerus_mirrored").quat = [ 0.924, 0.383, 0, 0]
            pass
        return spec



class IdInfo:
    def __init__(self, model: mujoco.MjModel):
        self.paddle_sid = model.site("paddle").id
        self.paddle_bid = model.body("paddle").id
        self.ball_sid = model.site("pingpong").id
        self.ball_bid = model.body("pingpong").id

        self.ball_bid = model.body("pingpong").id
        self.ball_gid = model.geom("pingpong").id

        self.target_sid = model.site("target").id
        self.paddle_handle_sid = model.site("paddle_handle").id 
        self.tip0_sid = model.site("THtip").id  
        self.tip1_sid = model.site("IFtip").id  
        self.tip2_sid = model.site("MFtip").id  
        self.tip3_sid = model.site("RFtip").id  
        self.tip4_sid = model.site("LFtip").id  
        self.palm_sid = model.site("S_grasp").id  

        self.own_half_gid = model.geom("coll_own_half").id
        self.paddle_gid = model.geom("pad").id
        self.opponent_half_gid = model.geom("coll_opponent_half").id
        self.ground_gid = model.geom("ground").id
        self.net_gid = model.geom("coll_net").id

        myo_bodies = [model.body(i).id for i in range(model.nbody)
                      if not model.body(i).name.startswith("ping")
                      and "paddle" not in model.body(i).name
                      and not model.body(i).name in ["pingpong"]]
        self.myo_body_range = (min(myo_bodies), max(myo_bodies))

        # TODO add locomotion joint ids

        self.myo_joint_range = np.concatenate([model.joint(i).qposadr for i in range(model.njnt)
                                            if not model.joint(i).name.startswith("ping")
                                            and not model.joint(i).name == "pingpong_freejoint"
                                            and not model.joint(i).name == "paddle_freejoint"])

        self.myo_dof_range = np.concatenate([model.joint(i).dofadr for i in range(model.njnt)
                                            if not model.joint(i).name.startswith("ping")
                                            and not model.joint(i).name == "paddle_freejoint"])


class PingpongContactLabels(enum.Enum):
    PADDLE = 0 # TODO: Remove collisions with myo
    OWN = 1
    OPPONENT = 2
    GROUND = 3
    NET = 4
    ENV = 5


class ContactTrajIssue(enum.Enum):
    OWN_HALF = 0
    MISS = 1
    NO_PADDLE = 2
    DOUBLE_TOUCH = 3


def get_ball_contact_labels(model: mujoco.MjModel, data: mujoco.MjData, id_info: IdInfo):
    for con in data.contact:
        if model.geom(con.geom1).bodyid == id_info.ball_bid:
            yield geom_id_to_label(con.geom2, id_info)
        elif model.geom(con.geom2).bodyid == id_info.ball_bid:
            yield geom_id_to_label(con.geom1, id_info)


def geom_id_to_label(body_id, id_info: IdInfo):
    if body_id == id_info.paddle_gid:
        return PingpongContactLabels.PADDLE
    elif body_id == id_info.own_half_gid:
        return PingpongContactLabels.OWN
    elif body_id == id_info.opponent_half_gid:
        return PingpongContactLabels.OPPONENT
    elif body_id == id_info.net_gid:
        return PingpongContactLabels.NET
    elif body_id == id_info.ground_gid:
        return PingpongContactLabels.GROUND
    else:
        return PingpongContactLabels.ENV


def evaluate_pingpong_trajectory(contact_trajectory: List[set]):
    has_hit_paddle = False
    has_bounced_from_paddle = False
    has_bounced_from_table = False
    own_contact_count = 0
    own_contact_phase_done = False

    for s in contact_trajectory:
        if PingpongContactLabels.PADDLE not in s and has_hit_paddle:
            has_bounced_from_paddle = True
        if PingpongContactLabels.PADDLE in s and has_bounced_from_paddle:
            return ContactTrajIssue.DOUBLE_TOUCH
        if PingpongContactLabels.PADDLE in s:
            has_hit_paddle = True
        if PingpongContactLabels.OWN in s:
            if not has_bounced_from_table:
                # Start of initial bounce from serving
                has_bounced_from_table = True
                own_contact_count = 1
            elif not own_contact_phase_done:
                own_contact_count += 1
                if own_contact_count > 2: #initial serving bounce has contact for 2 timesteps
                    own_contact_phase_done = True
                    return ContactTrajIssue.OWN_HALF
            else:
                return ContactTrajIssue.OWN_HALF
        elif has_bounced_from_table:
            # Exit the initial own bounce phase
            own_contact_phase_done = True

        if PingpongContactLabels.OPPONENT in s:
            if has_hit_paddle:
                return None
            else:
                return ContactTrajIssue.NO_PADDLE

    return ContactTrajIssue.MISS

