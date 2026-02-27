import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
import numpy as np
from rl_games.interfaces.base_algorithm import BaseAlgorithm
from rl_games.algos_torch import model_builder, torch_ext
from rl_games.common import vecenv, schedulers, experience
from rl_games.common.a2c_common import print_statistics
import os
from datetime import datetime
import time
from torch.utils.tensorboard import SummaryWriter

def swap_and_flatten01(arr):
    """
    swap and then flatten axes 0 and 1
    """
    if arr is None:
        return arr
    s = arr.size()
    return arr.transpose(0, 1).reshape(s[0] * s[1], *s[2:])


class ImitationAgent(BaseAlgorithm):
    def __init__(self, base_name, params):
        self.config = config = params['config']
        # print(config)

        # Load networks similar to other agents
        self.load_networks(params)
        self.base_init(base_name, config)
        self.action_range = [
            float(self.env_info['action_space'].low.min()),
            float(self.env_info['action_space'].high.max())
        ]
        print('action ranges:', self.action_range, float(self.env_info['action_space'].low.min()), float(self.env_info['action_space'].high.max()))
        self.load_teacher_network(params)
        
        # Imitation learning specific parameters
        self.batch_size = config.get("batch_size", 256)
        self.learning_rate = 3e-4 #config.get("learning_rate", 1e-4)  # Lower default learning rate
        self.normalize_input = config.get("normalize_input", False)
        self.num_warmup_steps = config["num_warmup_steps"]
        self.num_warmup_steps_dagger = config.get("num_warmup_steps_dagger", 10)
        self.demonstration_buffer_size = config.get("demonstration_buffer_size", 100000)
        self.horizon_length = config.get("horizon_length", 10)
        self.beta = config.get("beta", 0.5)  # Weight for behavioral cloning vs adversarial loss
        # Store params for later use after base_init
        self.params = params
        self.max_env_steps = config.get("max_env_steps", 1000)
        # Initialize models
        self.init_models()

        
        print(f"Environment action space: {self.env_info['action_space']}")
        print(f"Action range set to: {self.action_range}")
        
        # Load teacher model from checkpoint if provided
        teacher_checkpoint = config.get('teacher_checkpoint', None)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)

        if self.model.is_rnn():
            self.is_rnn = True
            self.rnn_states = self.model.get_default_rnn_state()
            self.rnn_states[0] = self.rnn_states[0].to(self._device)
            print('got default rnn states', len(self.rnn_states), self.rnn_states[0].device)
            self.seq_length = self.horizon_length
        # Demonstration buffer for storing expert trajectories
        if not self.is_rnn:
            self.demonstration_buffer = experience.VectorizedReplayBuffer(self.env_info['observation_space'].shape,
                                                                          self.env_info['action_space'].shape,
                                                                          self.demonstration_buffer_size,
                                                                          self._device)
        else:
            obs_shape = (self.seq_length, self.env_info['observation_space'].shape[0])
            act_shape = (self.seq_length, self.env_info['action_space'].shape[0])
            print('buffer size', obs_shape)
            self.demonstration_buffer = experience.VectorizedRnnReplayBuffer(obs_shape,
                                                                             self.seq_length,
                                                                             (2, 32),
                                                                             act_shape,
                                                                             self.demonstration_buffer_size,
                                                                             self._device)

        self.algo_observer = config.get('features', {}).get('observer')
        
    
    @property
    def device(self):
        return self._device

    def clear_stats(self):
        self.game_rewards.clear()
        self.game_lengths.clear()
        self.mean_rewards = self.last_mean_rewards = -1000000000
        if self.algo_observer:
            self.algo_observer.after_clear_stats()
    
    def init_tensors(self):
        batch_size = self.num_agents * self.num_actors

        self.current_rewards = torch.zeros(batch_size, dtype=torch.float32, device=self._device)
        self.current_lengths = torch.zeros(batch_size, dtype=torch.long, device=self._device)

        self.dones = torch.zeros((batch_size,), dtype=torch.uint8, device=self._device) 

    def load_networks(self, params):
        builder = model_builder.ModelBuilder()
        self.config['network'] = builder.load(params)

    def load_teacher_network(self, params):
        builder = model_builder.ModelBuilder()

        # Check if we have a separate teacher network config
        if 'teacher_network' in params:
            print("Loading separate teacher network architecture")
            teacher_params = dict(params)
            teacher_params['network'] = params['teacher_network']
            self.teacher_network_config = builder.load(teacher_params)
        else:
            print("Using same architecture for teacher as student")
            # Use same network config as student
            self.teacher_network_config = self.config['network']
    
    def load_teacher_model(self, checkpoint_path):
        """Load teacher model from checkpoint"""
        print(f"Attempting to load teacher model from: {checkpoint_path}")
        
        if not os.path.exists(checkpoint_path):
            print(f"ERROR: Teacher checkpoint not found at {checkpoint_path}")
            return False
            
        try:
            checkpoint = torch_ext.load_checkpoint(checkpoint_path)
            print(f"Checkpoint loaded successfully. Keys: {checkpoint.keys()}")
            
            # Handle different possible checkpoint formats
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
                print("Using 'model' key from checkpoint")
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
                print("Using 'state_dict' key from checkpoint")
            else:
                state_dict = checkpoint
                print("Using entire checkpoint as state_dict")
            
            print(f"State dict keys: {list(state_dict.keys())[:10]}...")  # Show first 10 keys
            
            # Try to load the state dict with detailed logging
            missing_keys, unexpected_keys = self.teacher_model.load_state_dict(state_dict, strict=False)
            
            if missing_keys:
                print(f"WARNING: Missing keys in teacher model: {missing_keys[:5]}...")  # Show first 5
            if unexpected_keys:
                print(f"WARNING: Unexpected keys in checkpoint: {unexpected_keys[:5]}...")  # Show first 5
                
            print(f"Successfully loaded teacher model from {checkpoint_path}")
            
            # Set teacher model to evaluation mode
            self.teacher_model.eval()
            for param in self.teacher_model.parameters():
                param.requires_grad = False
                
            return True
                
        except Exception as e:
            print(f"ERROR loading teacher checkpoint: {e}")
            print("Teacher model will use random initialization")
            import traceback
            traceback.print_exc()
            return False

    def test_teacher_model(self):
        """Test teacher model with random observations"""
        print("Testing teacher model...")
        self.teacher_model.eval()
        
        # Create dummy observation
        dummy_obs = torch.randn((1, self.teacher_obs_shape[0]), device=self._device)
        
        input_dict = {
            'is_train': False,
            'prev_actions': None,
            'obs': dummy_obs,
            'rnn_states': None
        }
        
        try:
            with torch.no_grad():
                processed_obs = self.teacher_model.norm_obs(dummy_obs)
                input_dict['obs'] = processed_obs
                
                res_dict = self.teacher_model(input_dict)
                if 'actions' in res_dict:
                    raw_actions = res_dict['actions']  # Use mean actions for testing
                    print(f"Teacher test - RAW model output:")
                    print(f"  - Input obs shape: {dummy_obs.shape}")
                    print(f"  - Raw actions shape: {raw_actions.shape}")
                    print(f"  - Raw actions mean: {raw_actions.mean().item():.4f}")
                    print(f"  - Raw actions std: {raw_actions.std().item():.4f}")
                    print(f"  - Raw actions range: [{raw_actions.min().item():.4f}, {raw_actions.max().item():.4f}]")
                    print(f"  - Raw sigmas mean: {res_dict['sigmas'].mean().item():.4f}")
                    
                    # Test clamping
                    clamped_actions = raw_actions.clamp(*self.action_range)
                    print(f"Teacher test - AFTER clamping to {self.action_range}:")
                    print(f"  - Clamped mean: {clamped_actions.mean().item():.4f}")
                    print(f"  - Clamped std: {clamped_actions.std().item():.4f}")
                    print(f"  - Clamped range: [{clamped_actions.min().item():.4f}, {clamped_actions.max().item():.4f}]")
                else:
                    print(f"ERROR: Teacher model output missing 'mus' or 'sigmas': {res_dict.keys()}")
                    
        except Exception as e:
            print(f"ERROR: Teacher model test failed: {e}")
            import traceback
            traceback.print_exc()


    def init_models(self):
        """Initialize student and teacher models with their respective architectures"""
        # Set observation shapes after obs_shape is available
        self.teacher_obs_shape = (self.params['teacher_network'].get('obs_shape', self.obs_shape),)
        self.student_obs_shape = (self.params['network'].get('obs_shape', self.obs_shape),)
        
        student_obs_shape = self.student_obs_shape
        teacher_obs_shape = self.teacher_obs_shape
        print('spaces:', student_obs_shape, teacher_obs_shape)
        action_space = self.env_info['action_space']
        self.actions_num = action_space.shape[0]
        
        # Student model configuration
        student_net_config = {
            'obs_dim': student_obs_shape[0], #self.env_info["observation_space"].shape[0],
            'action_dim': self.env_info["action_space"].shape[0],
            'actions_num': self.actions_num,
            'input_shape': student_obs_shape,
            'normalize_input': True, #self.normalize_input,
            'is_train': True
        }
        
        # Teacher model configuration (might be different)
        # teacher_net_config = {
        #     'obs_dim': teacher_obs_shape[0], #self.env_info["observation_space"].shape[0],
        #     'action_dim': self.env_info["action_space"].shape[0],
        #     'actions_num': self.actions_num,
        #     'input_shape': teacher_obs_shape,
        #     'normalize_input': True, #self.normalize_input,
        # }
        teacher_net_config = {
            'obs_dim': teacher_obs_shape[0],
            'input_shape': teacher_obs_shape,
            'actions_num': 4,
            'num_seqs': self.num_actors * self.num_agents,
            'value_size': 1,
            'normalize_value': True,
            'normalize_input': True,
        }
        # build_config = {
        #     'actions_num': self.actions_num,
        #     'input_shape': obs_shape,
        #     'num_seqs': self.num_actors * self.num_agents,
        #     'value_size': self.env_info.get('value_size', 1),
        #     'normalize_value': self.normalize_value,
        #     'normalize_input': self.normalize_input,
        # }

        print('Student net config:', student_net_config)
        print('Teacher net config:', teacher_net_config)
        
        # Build student model
        self.model = self.network.build(student_net_config)
        self.model.to(self._device)
        
        # Build teacher model with potentially different architecture
        self.teacher_model = self.teacher_network_config.build(teacher_net_config)
        self.teacher_model.to(self._device)
        
        # Load teacher model from checkpoint if provided
        teacher_checkpoint = self.config.get('teacher_checkpoint', None)
        if teacher_checkpoint:
            success = self.load_teacher_model(teacher_checkpoint)
            if success:
                # Test teacher model after loading
                self.test_teacher_model()
            else:
                print('Failed to load teacher model - using random weights!')
        else:
            print('No teacher checkpoint provided.')
            print('WARNING: Teacher model will use random weights!')

    def base_init(self, base_name, config):
        self.env_config = config.get('env_config', {})
        self.num_actors = config.get('num_actors', 1)
        self.env_name = config['env_name']
        print("Env name:", self.env_name)

        self.env_info = config.get('env_info')
        if self.env_info is None:
            self.vec_env = vecenv.create_vec_env(self.env_name, self.num_actors, **self.env_config)
            self.env_info = self.vec_env.get_env_info()
        else:
            self.vec_env = None

        self._device = config.get('device', 'cuda:0')
        self.ppo_device = self._device
        #temporary for Isaac gym compatibility
        print('Env info:')
        print(self.env_info)

        self.observation_space = self.env_info['observation_space']
        self.weight_decay = config.get('weight_decay', 0.0)
        #self.use_action_masks = config.get('use_action_masks', False)
        self.is_train = config.get('is_train', True)

        self.c_loss = nn.MSELoss()
        # self.c2_loss = nn.SmoothL1Loss()

        self.save_best_after = config.get('save_best_after', 500)
        self.print_stats = config.get('print_stats', True)
        self.rnn_states = None
        self.name = base_name

        self.max_epochs = self.config.get('max_epochs', -1)
        self.max_frames = self.config.get('max_frames', -1)

        self.save_freq = config.get('save_frequency', 0)

        self.network = self.config['network']
        self.rewards_shaper = config['reward_shaper']
        self.num_agents = self.env_info.get('agents', 1)
        self.obs_shape = self.observation_space.shape
        #self.teacher_obs_shape = self.teacher_network_config.get('obs_shape', self.obs_shape)
        self.games_to_track = self.config.get('games_to_track', 100)
        self.game_rewards = torch_ext.AverageMeter(1, self.games_to_track).to(self._device)
        self.game_lengths = torch_ext.AverageMeter(1, self.games_to_track).to(self._device)
        self.obs = None

        self.min_alpha = torch.tensor(np.log(1)).float().to(self._device)

        self.frame = 0
        self.epoch_num = 0
        self.update_time = 0
        self.last_mean_rewards = -1000000000
        self.play_time = 0

        # TODO: put it into the separate class
        pbt_str = ''
        self.population_based_training = config.get('population_based_training', False)
        if self.population_based_training:
            # in PBT, make sure experiment name contains a unique id of the policy within a population
            pbt_str = f'_pbt_{config["pbt_idx"]:02d}'
        full_experiment_name = config.get('full_experiment_name', None)
        if full_experiment_name:
            print(f'Exact experiment name requested from command line: {full_experiment_name}')
            self.experiment_name = full_experiment_name
        else:
            self.experiment_name = config['name'] + pbt_str + datetime.now().strftime("_%d-%H-%M-%S")
        self.train_dir = config.get('train_dir', 'runs')

        # a folder inside of train_dir containing everything related to a particular experiment
        self.experiment_dir = os.path.join(self.train_dir, self.experiment_name)

        # folders inside <train_dir>/<experiment_dir> for a specific purpose
        self.nn_dir = os.path.join(self.experiment_dir, 'nn')
        self.summaries_dir = os.path.join(self.experiment_dir, 'summaries')

        os.makedirs(self.train_dir, exist_ok=True)
        os.makedirs(self.experiment_dir, exist_ok=True)
        os.makedirs(self.nn_dir, exist_ok=True)
        os.makedirs(self.summaries_dir, exist_ok=True)

        self.writer = SummaryWriter('runs/' + config['name'] + datetime.now().strftime("_%d-%H-%M-%S"))
        print("Run Directory:", config['name'] + datetime.now().strftime("_%d-%H-%M-%S"))

        self.is_tensor_obses = False
        self.is_rnn = False
        self.last_rnn_indices = None
        self.last_state_indices = None
        
    def update_net(self, obs, target_action, reward, next_obs, not_done, step, rnn_state=None):
        if self.is_rnn:
            rnn_state = [rnn_state.permute(1,0,2).contiguous()]
        action = self.act(obs, self.env_info["action_space"].shape, rnn_states=rnn_state)
        # print('update action', action.shape, target_action.shape)
        bc_loss = self.c_loss(action, target_action)
        
        # Debug: print action statistics
        if step % 100 == 0:  # Print every 100 steps
            print(f"Step {step}: Action mean: {action.mean().item():.4f}, Target mean: {target_action.mean().item():.4f}")
            print(f"Step {step}: Action std: {action.std().item():.4f}, Target std: {target_action.std().item():.4f}")
            print(f"Step {step}: Loss: {bc_loss.item():.6f}")
        
        self.optimizer.zero_grad(set_to_none=True)
        bc_loss.backward()
        
        # Add gradient clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        if step % 100 == 0:
            print(f"Step {step}: Gradient norm: {grad_norm:.4f}")
        
        self.optimizer.step()

        return bc_loss.detach()


    def update(self, step):
        if self.is_rnn:
            obs, target_action, reward, next_obs, done, rnn_state = self.demonstration_buffer.sample(self.batch_size)
            obs = swap_and_flatten01(obs)
            target_action = swap_and_flatten01(target_action)
            not_done = ~done
            rnn_state = rnn_state.to(self._device)
            obs = obs.to(self._device)
            # Don't preproc here - it will be done in act() method
            # print('obs shape', obs.shape, target_action.shape, rnn_state.shape)
            mse_loss = self.update_net(obs, target_action, reward, next_obs, not_done, step, rnn_state)
        else:
            obs, target_action, reward, next_obs, done = self.demonstration_buffer.sample(self.batch_size)
            not_done = ~done
            # Don't preproc here - it will be done in act() method
            mse_loss = self.update_net(obs, target_action, reward, next_obs, not_done, step)
        return mse_loss
    
    # sample = True for stochastic action, False for deterministic ?????
    def play_steps(self, random_exploration=False, dagger=False):
        total_time_start = time.perf_counter()
        total_update_time = 0
        total_time = 0
        step_time = 0.0
        mse_losses = []

        obs = self.obs
        if isinstance(obs, dict):
            obs = self.obs['obs']
        next_obs_processed = obs.clone()
        if self.is_rnn:
            for h in self.rnn_states:
                h.detach_()
            rnn_state = self.rnn_states[0].clone()
            obs_seq, act_seq, rew_seq, next_obs_seq, done_seq = [], [], [], [], []
            

        for s in range(self.horizon_length):
            self.set_eval()
            obs = self.obs
            if isinstance(obs, dict):
                obs = self.obs['obs']
            with torch.no_grad():
                target_action = self.act(obs, self.env_info["action_space"].shape, sample=False, teacher=True)
            if random_exploration:
                action = torch.rand((self.num_actors, *self.env_info["action_space"].shape), device=self._device) * 2.0 - 1.0
            elif dagger:
                with torch.no_grad():
                    action = self.act(obs, self.env_info["action_space"].shape, sample=False)
            else:
                action = target_action

            step_start = time.perf_counter()
            with torch.no_grad():
                next_obs, rewards, dones, infos = self.env_step(action)
            step_end = time.perf_counter()
            # print('next obs', next_obs['obs'][2:4,:4], action[2:4])
            self.current_rewards += rewards
            self.current_lengths += 1

            total_time += (step_end - step_start)
            step_time += (step_end - step_start)

            all_done_indices = dones.nonzero(as_tuple=False)
            done_indices = all_done_indices[::self.num_agents]
            self.game_rewards.update(self.current_rewards[done_indices])
            self.game_lengths.update(self.current_lengths[done_indices])

            not_dones = 1.0 - dones.float()

            if self.algo_observer:
                self.algo_observer.process_infos(infos, done_indices)

            #no_timeouts = self.current_lengths != self.max_env_steps
            # dones = dones * no_timeouts

            self.current_rewards = self.current_rewards * not_dones
            self.current_lengths = self.current_lengths * not_dones

            next_obs_processed = next_obs['obs']
            rewards = self.rewards_shaper(rewards)
            
            if self.is_rnn:
                obs_seq.append(obs.clone())
                act_seq.append(target_action.clone())
                rew_seq.append(torch.unsqueeze(rewards, 1).clone())
                next_obs_seq.append(next_obs_processed.clone())
                done_seq.append(torch.unsqueeze(dones, 1).clone())
            else:
             self.demonstration_buffer.add(obs.clone(), target_action, torch.unsqueeze(rewards, 1), next_obs_processed, torch.unsqueeze(dones, 1))
            # obs = next_obs_processed.clone()
            # self.obs['obs'] = next_obs_processed

        if self.is_rnn:
            obs_seq = (torch.stack(obs_seq, dim=1))  # (batch, seq_len, obs_dim)
            act_seq = (torch.stack(act_seq, dim=1))  # (batch, seq_len, action_dim)
            rew_seq = (torch.stack(rew_seq, dim=1))  # (batch, seq_len, 1)
            next_obs_seq = (torch.stack(next_obs_seq, dim=1))  # (batch, seq_len, obs_dim)
            done_seq = (torch.stack(done_seq, dim=1))  # (batch, seq_len, 1)

            self.demonstration_buffer.add(obs_seq, act_seq, rew_seq, next_obs_seq, done_seq, rnn_state.permute(1,0,2).contiguous())    

        if not random_exploration:
            self.set_train()

            update_time_start = time.perf_counter()
            
            # Perform multiple updates per epoch if we have enough data
            num_updates = max(1, self.demonstration_buffer.idx // self.batch_size)
            num_updates = min(num_updates, 10)  # Cap at 10 updates per epoch to avoid overfitting
            
            for _ in range(num_updates):
                if self.demonstration_buffer.idx >= self.batch_size:
                    mse_loss = self.update(self.epoch_num)
                    mse_losses.append(mse_loss)
            
            update_time_end = time.perf_counter()
            update_time = update_time_end - update_time_start
            
            print(f"Performed {len(mse_losses)} updates, buffer size: {self.demonstration_buffer.idx}")
        else:
            update_time = 0

        total_update_time += update_time

        total_time_end = time.perf_counter()
        total_time = total_time_end - total_time_start
        play_time = total_time - total_update_time

        return step_time, play_time, total_update_time, total_time, mse_losses
    

    
    def train_epoch(self):
        random_exploration = False #self.epoch_num < self.num_warmup_steps
        dagger = self.epoch_num > self.num_warmup_steps_dagger
        return self.play_steps(random_exploration, dagger)

      
    def restore(self, fn, set_epoch=True):
        if not os.path.exists(fn):
            raise FileNotFoundError(f"Checkpoint file not found: {fn}")
        checkpoint = torch_ext.load_checkpoint(fn)
        self.set_weights(checkpoint)
 

    def save(self, fn):
        """Save model checkpoint"""
        weights = self.get_weights()
        torch_ext.save_checkpoint(fn, weights)

    def save_teacher(self, fn):
        """Save model checkpoint"""
        weights = self.get_weights_teacher()
        torch_ext.save_checkpoint(fn, weights)

    def get_weights(self):
        print("Loading weights")
        state = {'model': self.model.state_dict(),
                    'optimizer': self.optimizer.state_dict()}
        if self.normalize_input:
            state['running_mean_std'] = self.model.running_mean_std.state_dict()
        return state

    def get_weights_teacher(self):
        print("Loading weights")
        state = {'model': self.teacher_model.state_dict()}
        if self.normalize_input:
            state['running_mean_std'] = self.teacher_model.running_mean_std.state_dict()
        return state
    
    def set_weights(self, weights):
        self.model.load_state_dict(weights['model'])
        if self.normalize_input and 'running_mean_std' in weights:
            self.model.running_mean_std.load_state_dict(weights['running_mean_std'])
        if 'optimizer' in weights:
            self.optimizer.load_state_dict(weights['optimizer'])

    def get_full_state_weights(self):
        print("Loading full weights")
        state = self.get_weights()

        state['epoch'] = self.epoch_num
        state['frame'] = self.frame
        state['optimizer'] = self.optimizer.state_dict()  
        return state

    def set_full_state_weights(self, weights, set_epoch=True):
        self.set_weights(weights)

        if set_epoch:
            self.epoch_num = weights['epoch']
            self.frame = weights['frame']

        self.optimizer.load_state_dict(weights['optimizer'])
        self.last_mean_rewards = weights.get('last_mean_rewards', -1000000000)

        if self.vec_env is not None:
            env_state = weights.get('env_state', None)
            self.vec_env.set_env_state(env_state)

    def get_param(self, param_name):
        pass

    def set_param(self, param_name, param_value):
        pass

    def set_eval(self):
        self.model.eval()

    def set_train(self):
        self.model.train()

    def preproc_obs(self, obs, teacher = False):
        if isinstance(obs, dict):
            obs = obs['obs']
        if teacher:
            obs = self.teacher_model.norm_obs(obs)
        else:
            # Only slice if needed and obs has enough dimensions
            if len(obs.shape) > 1 and obs.shape[-1] > self.student_obs_shape[0]:
                obs = self.model.norm_obs(obs[:,:self.student_obs_shape[0]])
            else:
                obs = self.model.norm_obs(obs)
        return obs

    def obs_to_tensors(self, obs):
        obs_is_dict = isinstance(obs, dict)
        if obs_is_dict:
            upd_obs = {}
            for key, value in obs.items():
                upd_obs[key] = self._obs_to_tensors_internal(value)
        else:
            upd_obs = self.cast_obs(obs)
        if not obs_is_dict or 'obs' not in obs:
            upd_obs = {'obs': upd_obs}

        return upd_obs
    
    def cast_obs(self, obs):
        if isinstance(obs, torch.Tensor):
            self.is_tensor_obses = True
        elif isinstance(obs, np.ndarray):
            assert(self.observation_space.dtype != np.int8)
            if self.observation_space.dtype == np.uint8:
                obs = torch.ByteTensor(obs).to(self._device)
            else:
                obs = torch.FloatTensor(obs).to(self._device)

        return obs

    def _obs_to_tensors_internal(self, obs):
        if isinstance(obs, dict):
            upd_obs = {}
            for key, value in obs.items():
                upd_obs[key] = self._obs_to_tensors_internal(value)
        else:
            upd_obs = self.cast_obs(obs)

        return upd_obs

    def preprocess_actions(self, actions):
        if not self.is_tensor_obses:
            actions = actions.cpu().numpy()

        return actions

    def env_step(self, actions):
        actions = self.preprocess_actions(actions)
        obs, rewards, dones, infos = self.vec_env.step(actions) # (obs_space) -> (n, obs_space)

        if self.is_tensor_obses:
            return self.obs_to_tensors(obs), rewards.to(self._device), dones.to(self._device), infos
        else:
            return torch.from_numpy(obs).to(self._device), torch.from_numpy(rewards).to(self._device), torch.from_numpy(dones).to(self._device), infos

    def env_reset(self):
        with torch.no_grad():
            obs = self.vec_env.reset()

        obs = self.obs_to_tensors(obs)

        return obs
    
    # def act(self, obs, action_dim, sample=False, teacher=False):
    #     obs = self.preproc_obs(obs)
    #     if not teacher:
    #         dist = self.model(obs)
    #     else:
    #         dist = self.teacher_model(obs)
    #     actions = dist.sample() if sample else dist.mean
    #     actions = actions.clamp(*self.action_range)
    #     if actions.ndim != 2:
    #         raise ValueError(f"Actions tensor must be 2-dimensional, got shape {actions.shape}")

    #     return actions

    def rescale_actions(self, low, high, action):
        d = (high - low) / 2.0
        m = (high + low) / 2.0
        scaled_action = action * d + m
        return scaled_action

    def act(self, obs, action_dim, sample = False, teacher = False, rnn_states = None):
        # processed_obs = self.preproc_obs(obs['obs'], teacher = teacher)
        input_dict = {
            'is_train': False,
            'prev_actions': None,
            'obs': obs, 
            'rnn_states': self.rnn_states
        }
        if not teacher:
            #print('student act')
            # Only slice if student obs shape is smaller than current obs
            #if len(input_dict['obs'].shape) > 1 and input_dict['obs'].shape[-1] > self.student_obs_shape[0]:
            #    input_dict['obs'] = self.preproc_obs(input_dict['obs'][:,:self.student_obs_shape[0]], teacher = False)
            #else:
            #    input_dict['obs'] = self.preproc_obs(input_dict['obs'], teacher = False)
            input_dict['obs'] = input_dict['obs'][:,:self.student_obs_shape[0]]
            #input_dict['is_train'] = True
            if rnn_states is not None:
                input_dict['seq_length'] = self.seq_length
                input_dict['rnn_states'] = rnn_states
            res_dict = self.model(input_dict)
            dist = torch.distributions.Normal(res_dict['mus'], res_dict['sigmas'], validate_args=False)
            raw_actions = dist.sample() if sample else dist.mean
        else:
            #print('teacher act')
            #input_dict['obs'] = self.preproc_obs(input_dict['obs'], teacher = True)
            res_dict =  self.teacher_model(input_dict)
            
            # Debug teacher actions (occasionally)
            if hasattr(self, '_debug_counter'):
                self._debug_counter += 1
            else:
                self._debug_counter = 0
                
            if self._debug_counter % 1000 == 0:  # Print every 1000 teacher calls
                print(f"[DEBUG] Teacher model output:")
                print(f"  Raw mus mean: {res_dict['mus'].mean().item():.4f}")
                print(f"  Raw mus range: [{res_dict['mus'].min().item():.4f}, {res_dict['mus'].max().item():.4f}]")
                print(f"  Sigmas mean: {res_dict['sigmas'].mean().item():.4f}")       
            raw_actions = res_dict['mus'] #dist.sample() if sample else dist.mean
            #print(raw_actions[2:4], input_dict['obs'][2:4,:4])
        #actions = raw_actions.clamp(*self.action_range)
        actions = res_dict['actions'] #raw_actions # torch.clamp(raw_actions, -1.0, 1.0)
        #print('actions', actions.min().item(), actions.max().item(), actions.mean().item(), actions.std().item())
        #actions = self.rescale_actions(self.actions_low, self.actions_high, torch.clamp(raw_actions, -1.0, 1.0))
        # Debug action clamping for teacher
        if teacher and hasattr(self, '_debug_counter') and self._debug_counter % 1000 == 0:
            print(f"[DEBUG] Action clamping:")
            print(f"  Raw actions mean: {raw_actions.mean().item():.4f}")
            print(f"  Raw actions range: [{raw_actions.min().item():.4f}, {raw_actions.max().item():.4f}]")
            print(f"  Action range: {self.action_range}")
            print(f"  Final actions mean: {actions.mean().item():.4f}")
            print(f"  Final actions range: [{actions.min().item():.4f}, {actions.max().item():.4f}]")
        # Update RNN states if model has them
        if 'rnn_states' in res_dict.keys() and not teacher and rnn_states is None:
            self.rnn_states = res_dict['rnn_states']
        if actions.ndim != 2:
            raise ValueError(f"Actions tensor must be 2-dimensional, got shape {actions.shape}")

        return actions


    def train(self):
        self.init_tensors()  # change it
        if self.algo_observer:
            self.algo_observer.after_init(self)
        total_time = 0
        # rep_count = 0

        self.obs = self.env_reset() # dict 'obs': tensor
        while True:
            self.epoch_num += 1
            step_time, play_time, update_time, epoch_total_time, mse_losses = self.train_epoch()

            total_time += epoch_total_time

            curr_frames = self.num_actors #* self.num_steps
            self.frame += curr_frames

            fps_step = curr_frames / step_time
            fps_step_inference = curr_frames / play_time
            fps_total = curr_frames / epoch_total_time

            print_statistics(self.print_stats, curr_frames, step_time, play_time, epoch_total_time, 
                self.epoch_num, self.max_epochs, self.frame, self.max_frames)

            # Print MSE loss for all epochs
            if len(mse_losses) > 0:
                mean_mse_loss = torch_ext.mean_list(mse_losses).item()
                print(f"Epoch {self.epoch_num}: MSE Loss = {mean_mse_loss:.6f}")
            else:
                print(f"Epoch {self.epoch_num}: Warmup phase (no training loss)")

            self.writer.add_scalar('performance/step_inference_il_update_fps', fps_total, self.frame)
            self.writer.add_scalar('performance/step_inference_fps', fps_step_inference, self.frame)
            self.writer.add_scalar('performance/step_fps', fps_step, self.frame)
            self.writer.add_scalar('performance/il_update_time', update_time, self.frame)
            self.writer.add_scalar('performance/step_inference_time', play_time, self.frame)
            self.writer.add_scalar('performance/step_time', step_time, self.frame)

            if self.epoch_num >= self.num_warmup_steps:
                mean_mse_loss = torch_ext.mean_list(mse_losses).item()
                self.writer.add_scalar('losses/mse_loss', mean_mse_loss, self.frame)
                #self.writer.add_scalar('losses/c1_loss', torch_ext.mean_list(critic1_losses).item(), self.frame)
                #self.writer.add_scalar('losses/c2_loss', torch_ext.mean_list(critic2_losses).item(), self.frame)
                #self.writer.add_scalar('losses/entropy', torch_ext.mean_list(entropies).item(), self.frame)

                #if alpha_losses[0] is not None:
                #    self.writer.add_scalar('losses/alpha_loss', torch_ext.mean_list(alpha_losses).item(), self.frame)
                #self.writer.add_scalar('info/alpha', torch_ext.mean_list(alphas).item(), self.frame)

            self.writer.add_scalar('info/epochs', self.epoch_num, self.frame)
            if self.algo_observer:
                self.algo_observer.after_print_stats(self.frame, self.epoch_num, total_time)

            if self.game_rewards.current_size > 0:
                mean_rewards = self.game_rewards.get_mean()
                mean_lengths = self.game_lengths.get_mean()

                self.writer.add_scalar('rewards/step', mean_rewards, self.frame)
                self.writer.add_scalar('rewards/time', mean_rewards, total_time)
                self.writer.add_scalar('episode_lengths/step', mean_lengths, self.frame)
                self.writer.add_scalar('episode_lengths/time', mean_lengths, total_time)
                checkpoint_name = self.config['name'] + '_ep_' + str(self.epoch_num) + '_rew_' + str(mean_rewards)

                should_exit = False

                if self.save_freq > 0:
                    if self.epoch_num % self.save_freq == 0:
                        self.save(os.path.join(self.nn_dir, 'last_' + checkpoint_name))

                if mean_rewards > self.last_mean_rewards and self.epoch_num >= self.save_best_after:
                    print('saving next best rewards: ', mean_rewards)
                    self.last_mean_rewards = mean_rewards
                    self.save(os.path.join(self.nn_dir, self.config['name']))
                    self.save_teacher(os.path.join(self.nn_dir, self.config['name']+'teach'))
                    if self.last_mean_rewards > self.config.get('score_to_win', float('inf')):
                        print('Maximum reward achieved. Network won!')
                        self.save(os.path.join(self.nn_dir, checkpoint_name))
                        should_exit = True

                if self.epoch_num >= self.max_epochs and self.max_epochs != -1:
                    if self.game_rewards.current_size == 0:
                        print('WARNING: Max epochs reached before any env terminated at least once')
                        mean_rewards = -np.inf

                    self.save(os.path.join(self.nn_dir, 'last_' + self.config['name'] + '_ep_' + str(self.epoch_num) \
                        + '_rew_' + str(mean_rewards).replace('[', '_').replace(']', '_')))
                    print('MAX EPOCHS NUM!')
                    should_exit = True

                if self.frame >= self.max_frames and self.max_frames != -1:
                    if self.game_rewards.current_size == 0:
                        print('WARNING: Max frames reached before any env terminated at least once')
                        mean_rewards = -np.inf

                    self.save(os.path.join(self.nn_dir, 'last_' + self.config['name'] + '_frame_' + str(self.frame) \
                        + '_rew_' + str(mean_rewards).replace('[', '_').replace(']', '_')))
                    print('MAX FRAMES NUM!')
                    should_exit = True

                update_time = 0

                if should_exit:
                    return self.last_mean_rewards, self.epoch_num