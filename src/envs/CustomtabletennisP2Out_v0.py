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
from src.envs.CustomtabletennisP2_v0 import TableTennisEnvV0


MAX_TIME = 3.0

MAX_TIME = 3.0

class TableTennisEnvOutV0(TableTennisEnvV0): 

# ...existing code...
    def reset(self, reset_qpos=None, reset_qvel=None, **kwargs):
        """
        Modified reset: with probability 0.35 we require the planned target_pos[1]
        to be high (> 0.7); with probability 0.35 require it to be low (< -0.5);
        otherwise (0.3) accept any target. If a reset attempt does not produce the
        requested category, we retry reset (up to max_attempts).
        """
        max_attempts = 60  

        
        r = self.np_random.uniform()
        if r < 0.4:
            want_category = 'up'
        elif r < 0.7:
            want_category = 'down'
        else:
            want_category = 'none'
        want_category = 'down'

        last_obs = None
        for attempt in range(1, max_attempts + 1):
            
            self.hit_occurred = False
            self.eval_after_hit = False
            self.angle_reward_given = False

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

            
            last_obs = super().reset(reset_qpos=reset_qpos_local, reset_qvel=self.init_qvel, **kwargs)

            
            ball_pos_sim = self.sim.data.site_xpos[self.id_info.ball_sid]
            ball_vel = self.get_sensor_by_name(self.sim.model, self.sim.data, "pingpong_vel_sensor")
            target_pos, target_quat, v_racket, target_pelvis, n, aux, t_hit, is_forehand = plan_contact_hitter(
                ball_pos_sim, ball_vel
            )

            
            if want_category == 'up':
                accept = (target_pos[1] > 0.7)
            elif want_category == 'down':
                accept = (target_pos[1] < -0.6)
            else:
                accept = True

            if accept:
                
                self.paddle_pos_target = target_pos
                self.paddle_ori_target = target_quat
                self.paddle_vel_target = v_racket
                self.target_pelvis_pos = target_pelvis
                self.t_hit = t_hit

                bid = self.sim.model.body_name2id('paddle_target')
                self.sim.model.body_pos[bid] = np.asarray(self.paddle_pos_target, dtype=self.sim.model.body_pos.dtype)
                self.sim.model.body_quat[bid] = np.asarray(self.paddle_ori_target, dtype=self.sim.model.body_quat.dtype)
                self.sim.forward()

                self.cur_rally = 0

                
                # print(f"reset attempt {attempt}: want_category={want_category}, target_y={target_pos[1]:.3f}")

                return last_obs
            else:
                
                continue

        
        
        try:
            self.paddle_pos_target  # check existence
        except Exception:
            
            ball_pos_sim = self.sim.data.site_xpos[self.id_info.ball_sid]
            ball_vel = self.get_sensor_by_name(self.sim.model, self.sim.data, "pingpong_vel_sensor")
            target_pos, target_quat, v_racket, target_pelvis, n, aux, t_hit, is_forehand = plan_contact_hitter(
                ball_pos_sim, ball_vel,
                z_low=1.1, z_high=1.28,
                p_land=np.array([-0.7, 0.045, 0.8]),
            )
            self.paddle_pos_target = target_pos
            self.paddle_ori_target = target_quat
            self.paddle_vel_target = v_racket
            self.target_pelvis_pos = target_pelvis
            self.t_hit = t_hit

            bid = self.sim.model.body_name2id('paddle_target')
            self.sim.model.body_pos[bid] = np.asarray(self.paddle_pos_target, dtype=self.sim.model.body_pos.dtype)
            self.sim.model.body_quat[bid] = np.asarray(self.paddle_ori_target, dtype=self.sim.model.body_quat.dtype)
            self.sim.forward()

        self.cur_rally = 0
        return last_obs

    # def reset(self, reset_qpos=None, reset_qvel=None, **kwargs):
    #     #self.sim.model.body_pos[self.object_bid] = self.np_random.uniform(**self.target_xyz_range)
    #     #self.sim.model.body_quat[self.object_bid] = euler2quat(self.np_random.uniform(**self.target_rxryrz_range))
        
    #     self.hit_occurred = False
    #     self.eval_after_hit = False
    #     self.angle_reward_given = False
        
    #     self.contact_trajectory = []
    #     self.init_qpos[:] = self.sim.model.key_qpos[0].copy()

    #     # the mass of the paddle slightly changes 
    #     if self.paddle_mass_range:
    #         self.sim.model.body_mass[self.id_info.paddle_bid] = self.np_random.uniform(
    #             *self.paddle_mass_range) 

    #     # friction of the ball changes 
    #     if self.ball_friction_range:
    #         self.sim.model.geom_friction[self.id_info.ball_gid] = self.np_random.uniform(**self.ball_friction_range)

    #     if self.ball_xyz_range is not None:
    #         ball_pos = self.np_random.uniform(**self.ball_xyz_range)
    #         self.sim.model.body_pos[self.id_info.ball_bid] = ball_pos
    #         self.init_qpos[self.ball_posadr : self.ball_posadr + 3] = ball_pos
        
    #     if self.qpos_noise_range is not None:
    #         joint_ranges = self.sim.model.jnt_range[:, 1] - self.sim.model.jnt_range[:, 0]
    #         noise_fraction = self.np_random.uniform(**self.qpos_noise_range, size=joint_ranges.shape)

    #         reset_qpos_local = self.init_qpos.copy()

    #         # apply noise to all but the last two joints for paddle and pingpong
    #         for j, adr in enumerate(self.sim.model.jnt_qposadr[:-2]):
    #             reset_qpos_local[adr] += noise_fraction[j] * joint_ranges[j]

    #             reset_qpos_local[adr] = np.clip(
    #                 reset_qpos_local[adr],
    #                 self.sim.model.jnt_range[j, 0],
    #                 self.sim.model.jnt_range[j, 1],
    #             )
    #     else:
    #         reset_qpos_local = reset_qpos if reset_qpos is not None else self.init_qpos

    #     if self.ball_qvel:            
    #         v_bounds = self.cal_ball_qvel(ball_pos)
    #         v_low, v_high = v_bounds[1], v_bounds[0]
    #         ball_vel = self.np_random.uniform(low=v_low, high=v_high)
    #         self.init_qvel[self.ball_dofadr : self.ball_dofadr + 3] = ball_vel
    #     obs = super().reset(reset_qpos=reset_qpos_local, reset_qvel=self.init_qvel,**kwargs)

    
    #     ball_pos = self.sim.data.site_xpos[self.id_info.ball_sid]
    #     ball_vel = self.get_sensor_by_name(self.sim.model, self.sim.data, "pingpong_vel_sensor")
    #     target_pos, target_quat, v_racket, target_pelvis, n, aux, t_hit, is_forehand = plan_contact_hitter(
    #                                                                                             ball_pos, ball_vel,
    #                                                                                             z_low=1.1, z_high=1.28,
    #                                                                                             p_land=np.array([-0.7, 0.045, 0.8]),
    #                                                                                         )
    #     self.paddle_pos_target = target_pos
    #     self.paddle_ori_target = target_quat
    #     self.paddle_vel_target = v_racket
    #     self.target_pelvis_pos = target_pelvis
    #     self.t_hit = t_hit

    #     bid = self.sim.model.body_name2id('paddle_target')
    #     self.sim.model.body_pos[bid] = np.asarray(self.paddle_pos_target, dtype=self.sim.model.body_pos.dtype)
    #     self.sim.model.body_quat[bid] = np.asarray(self.paddle_ori_target, dtype=self.sim.model.body_quat.dtype)
    #     self.sim.forward()

    #     self.cur_rally = 0

    #     return obs