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
from src.envs.CustomtabletennisP2_v1 import TableTennisEnvV0

MAX_TIME = 3.0

class TableTennisEnvTrajOutV0(TableTennisEnvV0):

# ...existing code...
    def reset(self, reset_qpos=None, reset_qvel=None, **kwargs):
        """
        Modified reset: with probability 0.35 we require the planned target_pos[1]
        to be high (> 0.7); with probability 0.35 require it to be low (< -0.5);
        otherwise (0.3) accept any target. If a reset attempt does not produce the
        requested category, we retry reset (up to max_attempts).
        保留原有轨迹和准备点逻辑。
        """
        max_attempts = 1000 
        r = self.np_random.uniform()
        if r < 0.3:
            want_category = 'up'
        elif r < 0.3:
            want_category = 'down'
        else:
            want_category = 'none'
        want_category = 'none'

        for attempt in range(1, max_attempts + 1):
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
            else:
                ball_pos = None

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

            
            ball_pos_sim = self.sim.data.site_xpos[self.id_info.ball_sid]
            ball_vel_sim = self.get_sensor_by_name(self.sim.model, self.sim.data, "pingpong_vel_sensor")
            target_pos, target_quat, v_racket, target_pelvis, u, aux, t_hit, is_forehand = plan_contact_hitter(
                ball_pos_sim, ball_vel_sim 
            )

            
            if want_category == 'up':
                accept = (target_pos[1] > 0.7 and v_racket[0] < -0.5)
            elif want_category == 'down':
                accept = (
                    target_pos[0] > 1.22 and target_pos[0] < 1.32 and
                    target_pos[1] > -0.75 and target_pos[1] < -0.65 and
                    target_pos[2] > 0.88 and target_pos[2] < 0.90
                )
            else:
                accept = (v_racket[0] < 1.15  and target_pos[0] > 1.1 and target_pos[2] > 1.25 and target_pos[1] > -0.1 and target_pos[1] < 0.6) 

            if accept:
                # print(attempt, "attempts to reset succeeded for category:", want_category)
                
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
 