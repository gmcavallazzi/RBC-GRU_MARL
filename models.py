import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from typing import List, Dict, Tuple, Any


# ============================================================================
# Loss / Penalty Functions
# ============================================================================

def zero_mean_loss(actions: torch.Tensor) -> torch.Tensor:
    """Penalize deviations from zero mean across the action vector."""
    return torch.mean(actions.mean(dim=-1) ** 2)


def spatial_smoothness_loss(actions: torch.Tensor) -> torch.Tensor:
    """Penalize large differences between adjacent segments."""
    if actions.shape[-1] < 2:
        return torch.tensor(0.0, device=actions.device)
    diffs = actions[..., 1:] - actions[..., :-1]
    return torch.mean(diffs ** 2)


def temporal_smoothness_loss(actions: torch.Tensor, prev_actions: torch.Tensor) -> torch.Tensor:
    """Penalize rapid changes from previous actions."""
    return torch.mean((actions - prev_actions) ** 2)


def action_energy_loss(actions: torch.Tensor) -> torch.Tensor:
    """Penalize large action magnitudes (L2 norm), discouraging saturation at ±1."""
    return torch.mean(actions ** 2)


# ============================================================================
# Single-Agent Networks (TD3)
# ============================================================================

class CNNActor(nn.Module):
    """
    CNN Actor for single-agent cavity control.
    Input: (C, ny, nx) state fields (T, u, v, [prev_action])
    Output: (n_segments,) raw actions in [-1, 1]
    """
    def __init__(self, in_channels=3, n_segments=8, ny=64, nx=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
        )
        # Compute flattened size: 4 stride-2 convs reduce 64->4
        conv_out_h = ny // 16
        conv_out_w = nx // 16
        conv_flat = 128 * conv_out_h * conv_out_w

        self.fc = nn.Sequential(
            nn.Linear(conv_flat, 256),
            nn.LayerNorm(256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, n_segments),
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(module.weight, gain=0.01 if module == self.fc[-1] else 1.0)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def forward(self, x):
        features = self.conv(x)
        flat = features.view(features.size(0), -1)
        return torch.tanh(self.fc(flat))


class CNNCritic(nn.Module):
    """
    CNN Critic for single-agent TD3.
    Input: state (C, ny, nx) + action (expanded to spatial field)
    Output: scalar Q-value
    """
    def __init__(self, state_channels=3, n_segments=8, ny=64, nx=64):
        super().__init__()
        # Action is expanded to a 1-channel spatial field
        in_channels = state_channels + 1

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
        )
        conv_out_h = ny // 16
        conv_out_w = nx // 16
        conv_flat = 256 * conv_out_h * conv_out_w

        self.fc = nn.Sequential(
            nn.Linear(conv_flat, 512),
            nn.LayerNorm(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1),
        )
        self.n_segments = n_segments
        self.ny = ny
        self.nx = nx

    def _action_to_field(self, action):
        """Expand (batch, n_segments) action to (batch, 1, ny, nx) spatial field."""
        batch = action.size(0)
        field = torch.zeros(batch, 1, self.ny, self.nx, device=action.device)
        seg_width = self.nx // self.n_segments
        for k in range(self.n_segments):
            field[:, 0, :, k * seg_width:(k + 1) * seg_width] = action[:, k:k + 1].unsqueeze(-1)
        return field

    def forward(self, state, action):
        action_field = self._action_to_field(action)
        x = torch.cat([state, action_field], dim=1)
        features = self.conv(x)
        flat = features.view(features.size(0), -1)
        return self.fc(flat)


# ============================================================================
# Recurrent Actor Networks (GRU-based)
# ============================================================================

class RecurrentCNNActor(nn.Module):
    """
    GRU-augmented CNN Actor for single-agent cavity control.
    CNN encoder extracts spatial features per timestep, GRU processes temporal sequence.
    """
    def __init__(self, in_channels=3, n_segments=8, ny=64, nx=64, hidden_size=64):
        super().__init__()
        self.hidden_size = hidden_size
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
        )
        conv_flat = 128 * (ny // 8) * (nx // 8)
        self.feature_proj = nn.Linear(conv_flat, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_size, n_segments),
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(module.weight, gain=0.01 if isinstance(module, nn.Linear) and module.out_features in (1, self.fc[-1].out_features) else 1.0)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def _encode(self, x):
        """CNN encode: (B, C, H, W) -> (B, hidden_size)."""
        features = self.conv(x)
        return self.feature_proj(features.view(features.size(0), -1))

    def forward(self, x, hidden=None):
        """
        x: (B, C, H, W) single step or (B, T, C, H, W) sequence.
        Returns: (actions, new_hidden).
        """
        self.gru.flatten_parameters()
        if x.dim() == 4:
            proj = self._encode(x).unsqueeze(1)  # (B, 1, hidden)
            gru_out, hidden = self.gru(proj, hidden)
            return torch.tanh(self.fc(gru_out.squeeze(1))), hidden
        else:
            B, T = x.shape[:2]
            proj = self._encode(x.reshape(B * T, *x.shape[2:])).view(B, T, -1)
            gru_out, hidden = self.gru(proj, hidden)
            return torch.tanh(self.fc(gru_out)), hidden


class RecurrentPatchCNNActor(nn.Module):
    """
    GRU-augmented per-agent actor for multi-agent cavity control.
    """
    def __init__(self, in_channels=3, ny=64, obs_width=12, conv_channels=None, hidden_size=64):
        super().__init__()
        self.hidden_size = hidden_size
        if conv_channels is None:
            conv_channels = [16, 32]

        layers = []
        in_ch = in_channels
        for out_ch in conv_channels:
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
            ])
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)

        flat_size = conv_channels[-1] * (ny // 4) * (obs_width // 4)
        self.feature_proj = nn.Linear(flat_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.fc = nn.Sequential(
            nn.ReLU(),
            nn.Linear(hidden_size, 1),
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(module.weight, gain=0.01 if isinstance(module, nn.Linear) and module.out_features == 1 else 1.0)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def _encode(self, obs):
        """CNN encode: (B, C, H, W) -> (B, hidden_size)."""
        features = self.conv(obs)
        return self.feature_proj(features.view(features.size(0), -1))

    def forward(self, obs, hidden=None):
        """
        obs: (B, C, H, W) single step or (B, T, C, H, W) sequence.
        Returns: (actions, new_hidden).
        """
        self.gru.flatten_parameters()
        if obs.dim() == 4:
            proj = self._encode(obs).unsqueeze(1)
            gru_out, hidden = self.gru(proj, hidden)
            return torch.tanh(self.fc(gru_out.squeeze(1))), hidden
        else:
            B, T = obs.shape[:2]
            proj = self._encode(obs.reshape(B * T, *obs.shape[2:])).view(B, T, -1)
            gru_out, hidden = self.gru(proj, hidden)
            return torch.tanh(self.fc(gru_out)), hidden


class TD3Agent:
    """TD3 agent for single-agent cavity control."""

    def __init__(self, config, device):
        self.config = config
        self.device = device
        tc = config['training']
        sc = config['solver']
        cc = config.get('control', {})

        n_seg = cc.get('n_segments', 8)
        oc = config.get('observation', {})
        ds = oc.get('downsample_factor', 1)
        ny = sc.get('ny', 64) // ds
        nx = sc.get('nx', 64) // ds
        in_channels = 4 if oc.get('include_prev_action', False) else 3

        rc = config.get('recurrence', {})
        self.recurrent = rc.get('enabled', False)
        self.hidden_size = rc.get('hidden_size', 64)
        self.seq_len = rc.get('sequence_length', 16)
        self.burn_in = rc.get('burn_in_length', 8)

        if self.recurrent:
            self.actor = RecurrentCNNActor(in_channels, n_seg, ny, nx, self.hidden_size).to(device)
        else:
            self.actor = CNNActor(in_channels, n_seg, ny, nx).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic_1 = CNNCritic(in_channels, n_seg, ny, nx).to(device)
        self.critic_2 = CNNCritic(in_channels, n_seg, ny, nx).to(device)
        self.critic_target_1 = copy.deepcopy(self.critic_1)
        self.critic_target_2 = copy.deepcopy(self.critic_2)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=float(tc['actor_lr']))
        self.critic_optimizer = torch.optim.Adam(
            list(self.critic_1.parameters()) + list(self.critic_2.parameters()),
            lr=float(tc['critic_lr'])
        )

        self.gamma = tc['gamma']
        self.tau = tc['tau']
        self.noise_std = tc.get('exploration_noise', 0.1)
        self.policy_noise = tc.get('policy_noise', 0.2)
        self.noise_clip = tc.get('noise_clip', 0.5)
        self.policy_freq = tc.get('policy_freq', 2)
        self.lambda_zero = tc.get('lambda_zero', 10.0)
        self.lambda_smooth = tc.get('lambda_smooth', 0.1)
        self.lambda_temporal = tc.get('lambda_temporal', 0.1)
        self.lambda_energy = tc.get('lambda_energy', 0.0)
        self.gradient_clip = tc.get('gradient_clip', 0.5)
        self.n_segments = n_seg

        self.total_it = 0

        # Mixed-precision training
        self.use_amp = (device != 'cpu')
        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)

    def reset_hidden(self, batch_size=1):
        if not self.recurrent:
            return None
        return torch.zeros(1, batch_size, self.hidden_size, device=self.device)

    def select_action(self, state, hidden=None, add_noise=True):
        self.actor.eval()
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            if self.recurrent:
                action, hidden = self.actor(state_t, hidden)
                action = action.cpu().numpy()[0]
            else:
                action = self.actor(state_t).cpu().numpy()[0]
            if add_noise:
                noise = np.random.normal(0, self.noise_std, size=action.shape)
                action = np.clip(action + noise, -1.0, 1.0)
        self.actor.train()
        if self.recurrent:
            return action, hidden
        return action

    def train(self, replay_buffer, batch_size=64):
        self.total_it += 1

        if self.recurrent:
            return self._train_recurrent(replay_buffer, batch_size)
        return self._train_feedforward(replay_buffer, batch_size)

    def _train_feedforward(self, replay_buffer, batch_size):
        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

        state = torch.FloatTensor(state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        not_done = torch.FloatTensor(not_done).to(self.device)

        amp_dtype = torch.float16 if self.use_amp else torch.float32

        with torch.no_grad():
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(-1.0, 1.0)
            target_Q1 = self.critic_target_1(next_state, next_action)
            target_Q2 = self.critic_target_2(next_state, next_action)
            target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + not_done * self.gamma * target_Q

        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=amp_dtype):
            current_Q1 = self.critic_1(state, action)
            current_Q2 = self.critic_2(state, action)
            q_val = current_Q1.mean().item()
            critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        self.critic_optimizer.zero_grad()
        self.scaler.scale(critic_loss).backward()
        self.scaler.unscale_(self.critic_optimizer)
        torch.nn.utils.clip_grad_norm_(
            list(self.critic_1.parameters()) + list(self.critic_2.parameters()),
            self.gradient_clip)
        self.scaler.step(self.critic_optimizer)

        actor_loss_val = 0.0
        z_loss_val = 0.0
        s_loss_val = 0.0
        if self.total_it % self.policy_freq == 0:
            with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=amp_dtype):
                actor_actions = self.actor(state)
                actor_q = -self.critic_1(state, actor_actions).mean()
                z_loss = zero_mean_loss(actor_actions)
                s_loss = spatial_smoothness_loss(actor_actions)
                e_loss = action_energy_loss(actor_actions)
                actor_loss = actor_q + self.lambda_zero * z_loss + self.lambda_smooth * s_loss + self.lambda_energy * e_loss

            actor_loss_val = actor_loss.item()
            z_loss_val = z_loss.item()
            s_loss_val = s_loss.item()

            self.actor_optimizer.zero_grad()
            self.scaler.scale(actor_loss).backward()
            self.scaler.unscale_(self.actor_optimizer)
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.gradient_clip)
            self.scaler.step(self.actor_optimizer)

            self._soft_update_all()

        self.scaler.update()

        return critic_loss.item(), actor_loss_val, q_val, z_loss_val, s_loss_val

    def _train_recurrent(self, replay_buffer, batch_size):
        """Train with sequence batches for recurrent actor."""
        batch = replay_buffer.sample_sequences(batch_size, self.seq_len)
        # batch: states (B,T,C,H,W), actions (B,T,n_seg), next_states, rewards (B,T,1), not_done (B,T,1), mask (B,T)

        states = torch.FloatTensor(batch['states']).to(self.device)
        actions = torch.FloatTensor(batch['actions']).to(self.device)
        next_states = torch.FloatTensor(batch['next_states']).to(self.device)
        rewards = torch.FloatTensor(batch['rewards']).to(self.device)
        not_done = torch.FloatTensor(batch['not_done']).to(self.device)
        mask = torch.FloatTensor(batch['mask']).to(self.device)  # (B, T)

        B, T = states.shape[:2]
        amp_dtype = torch.float16 if self.use_amp else torch.float32

        # --- Critic update (feed-forward per timestep) ---
        states_flat = states.reshape(B * T, *states.shape[2:])
        actions_flat = actions.reshape(B * T, -1)
        next_states_flat = next_states.reshape(B * T, *next_states.shape[2:])
        rewards_flat = rewards.reshape(B * T, 1)
        not_done_flat = not_done.reshape(B * T, 1)
        mask_flat = mask.reshape(B * T)

        with torch.no_grad():
            noise = (torch.randn_like(actions_flat) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            if self.recurrent:
                next_act_seq, _ = self.actor_target(next_states.reshape(B * T, *next_states.shape[2:]))
                next_action = (next_act_seq + noise).clamp(-1.0, 1.0)
            else:
                next_action = (self.actor_target(next_states_flat) + noise).clamp(-1.0, 1.0)
            tQ1 = self.critic_target_1(next_states_flat, next_action)
            tQ2 = self.critic_target_2(next_states_flat, next_action)
            target_Q = rewards_flat + not_done_flat * self.gamma * torch.min(tQ1, tQ2)

        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=amp_dtype):
            cQ1 = self.critic_1(states_flat, actions_flat)
            cQ2 = self.critic_2(states_flat, actions_flat)
            q_val = cQ1.mean().item()
            c_loss1 = ((cQ1 - target_Q) ** 2 * mask_flat.unsqueeze(1)).sum() / mask_flat.sum().clamp(min=1)
            c_loss2 = ((cQ2 - target_Q) ** 2 * mask_flat.unsqueeze(1)).sum() / mask_flat.sum().clamp(min=1)
            critic_loss = c_loss1 + c_loss2

        self.critic_optimizer.zero_grad()
        self.scaler.scale(critic_loss).backward()
        self.scaler.step(self.critic_optimizer)

        # --- Actor update (recurrent over sequence) ---
        actor_loss_val = 0.0
        z_loss_val = 0.0
        s_loss_val = 0.0
        if self.total_it % self.policy_freq == 0:
            with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=amp_dtype):
                actor_actions_seq, _ = self.actor(states, None)  # (B, T, n_seg)

                # Mask: skip burn-in steps in actor loss
                actor_mask = mask.clone()
                actor_mask[:, :self.burn_in] = 0.0
                valid = actor_mask.sum().clamp(min=1)

                # Q loss per timestep
                act_flat = actor_actions_seq.reshape(B * T, -1)
                q_per_step = -self.critic_1(states_flat.detach(), act_flat).reshape(B, T)
                actor_q = (q_per_step * actor_mask).sum() / valid

                z_loss = zero_mean_loss(actor_actions_seq.reshape(B * T, -1))
                s_loss = spatial_smoothness_loss(actor_actions_seq.reshape(B * T, -1))
                e_loss = action_energy_loss(actor_actions_seq.reshape(B * T, -1))

                actor_loss = actor_q + self.lambda_zero * z_loss + self.lambda_smooth * s_loss + self.lambda_energy * e_loss

            actor_loss_val = actor_loss.item()
            z_loss_val = z_loss.item()
            s_loss_val = s_loss.item()

            self.actor_optimizer.zero_grad()
            self.scaler.scale(actor_loss).backward()
            self.scaler.step(self.actor_optimizer)

            self._soft_update_all()

        self.scaler.update()

        return critic_loss.item(), actor_loss_val, q_val, z_loss_val, s_loss_val

    def _soft_update_all(self):
        for param, target_param in zip(self.critic_1.parameters(), self.critic_target_1.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for param, target_param in zip(self.critic_2.parameters(), self.critic_target_2.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

    def save_checkpoint(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_1': self.critic_1.state_dict(),
            'critic_2': self.critic_2.state_dict(),
            'critic_target_1': self.critic_target_1.state_dict(),
            'critic_target_2': self.critic_target_2.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'total_it': self.total_it,
        }, path)

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(ckpt['actor'])
        self.actor_target.load_state_dict(ckpt['actor_target'])
        self.critic_1.load_state_dict(ckpt['critic_1'])
        self.critic_2.load_state_dict(ckpt['critic_2'])
        self.critic_target_1.load_state_dict(ckpt['critic_target_1'])
        self.critic_target_2.load_state_dict(ckpt['critic_target_2'])
        self.actor_optimizer.load_state_dict(ckpt['actor_optimizer'])
        self.critic_optimizer.load_state_dict(ckpt['critic_optimizer'])
        self.total_it = ckpt['total_it']


# ============================================================================
# Multi-Agent Networks (MADDPG)
# ============================================================================

class PatchCNNActor(nn.Module):
    """
    Per-agent actor for multi-agent cavity control.
    Input: (C, ny, obs_width) local vertical slice observation
    Output: scalar action in [-1, 1] (temperature deviation for one segment)
    """
    def __init__(self, in_channels=3, ny=64, obs_width=16, conv_channels=None):
        super().__init__()
        if conv_channels is None:
            conv_channels = [16, 32]

        layers = []
        in_ch = in_channels
        for out_ch in conv_channels:
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
            ])
            in_ch = out_ch

        self.conv = nn.Sequential(*layers)
        # After 2 pooling ops: ny/4 x obs_width/4
        flat_size = conv_channels[-1] * (ny // 4) * (obs_width // 4)
        self.fc = nn.Sequential(
            nn.Linear(flat_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.xavier_uniform_(module.weight, gain=0.01 if isinstance(module, nn.Linear) and module.out_features == 1 else 1.0)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0.0)

    def forward(self, obs):
        """obs: (batch, C, ny, obs_width) -> (batch, 1) action."""
        x = self.conv(obs)
        x = x.view(x.size(0), -1)
        return torch.tanh(self.fc(x))


class SharedCritic(nn.Module):
    """
    Centralized critic for MADDPG.
    Input: full state fields (C, ny, nx) + all agent actions as a 1-channel field
    Output: scalar Q-value
    """
    def __init__(self, state_channels=3, n_segments=8, ny=64, nx=64,
                 conv_channels=None, mlp_layers=None):
        super().__init__()
        if conv_channels is None:
            conv_channels = [32, 64, 32]
        if mlp_layers is None:
            mlp_layers = [256, 128]

        in_ch = state_channels + 1  # state + action field
        layers = []
        for out_ch in conv_channels:
            layers.extend([
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(4, out_ch),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
            ])
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)

        final_h = ny // (2 ** len(conv_channels))
        final_w = nx // (2 ** len(conv_channels))
        conv_flat = conv_channels[-1] * final_h * final_w

        mlp = [nn.LayerNorm(conv_flat)]
        prev = conv_flat
        for h in mlp_layers:
            mlp.extend([nn.Linear(prev, h), nn.LayerNorm(h), nn.ReLU()])
            prev = h
        self.mlp = nn.Sequential(*mlp)
        self.output = nn.Linear(prev, 1)
        self.n_segments = n_segments
        self.ny = ny
        self.nx = nx

    def _action_to_field(self, actions):
        """Convert (batch, n_agents, 1) actions to (batch, 1, ny, nx) field."""
        batch = actions.size(0)
        field = torch.zeros(batch, 1, self.ny, self.nx, device=actions.device)
        seg_width = self.nx // self.n_segments
        for k in range(self.n_segments):
            field[:, 0, :, k * seg_width:(k + 1) * seg_width] = actions[:, k, 0:1].unsqueeze(-1)
        return field

    def forward(self, state_fields, actions):
        """
        state_fields: (batch, C, ny, nx)
        actions: (batch, n_agents, 1)
        """
        act_field = self._action_to_field(actions)
        x = torch.cat([state_fields, act_field], dim=1)
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.mlp(x)
        return self.output(x)


class SharedPolicyMADDPG:
    """
    Multi-Agent DDPG with shared policy.
    All agents share the same PatchCNNActor (or RecurrentPatchCNNActor). Centralized SharedCritic.
    """
    def __init__(self, config, device='cpu'):
        self.device = device
        mc = config['maddpg']
        sc = config['solver']
        cc = config.get('control', {})
        oc = config.get('observation', {})

        self.n_agents = cc.get('n_segments', 8)
        ds = oc.get('downsample_factor', 1)
        ny = sc.get('ny', 64) // ds
        nx = sc.get('nx', 64) // ds
        seg_width = nx // self.n_agents
        obs_width = 3 * seg_width   # left segment + own + right segment
        in_channels = 4 if oc.get('include_prev_action', False) else 3

        rc = config.get('recurrence', {})
        self.recurrent = rc.get('enabled', False)
        self.hidden_size = rc.get('hidden_size', 64)
        self.seq_len = rc.get('sequence_length', 16)
        self.burn_in = rc.get('burn_in_length', 8)

        self.gamma = mc.get('gamma', 0.995)
        self.tau = mc.get('tau', 0.005)
        self.gradient_clip = mc.get('gradient_clip', 0.5)
        self.lambda_temporal = mc.get('lambda_temporal', 0.5)
        self.lambda_spatial = mc.get('lambda_spatial', 0.5)
        self.lambda_zero = mc.get('lambda_zero', 0.1)
        self.lambda_energy = mc.get('lambda_energy', 0.0)
        self.diff_zero_mean = mc.get('differentiable_zero_mean', False)

        actor_ch = mc.get('actor_channels', [16, 32])
        critic_conv = mc.get('critic_conv', [32, 64, 32])
        critic_mlp = mc.get('critic_mlp', [256, 128])

        if self.recurrent:
            self.actor = RecurrentPatchCNNActor(in_channels, ny, obs_width, actor_ch, self.hidden_size).to(device)
        else:
            self.actor = PatchCNNActor(in_channels, ny, obs_width, actor_ch).to(device)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic = SharedCritic(in_channels, self.n_agents, ny, nx, critic_conv, critic_mlp).to(device)
        self.critic_target = copy.deepcopy(self.critic)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=float(mc.get('actor_lr', 0.00025)))
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=float(mc.get('critic_lr', 0.00008)))

        self.ny = ny
        self.nx = nx
        self.obs_width = obs_width
        self.in_channels = in_channels

        # Mixed-precision training
        self.use_amp = (device != 'cpu')
        self.scaler = torch.amp.GradScaler(enabled=self.use_amp)

    def reset_hidden(self, batch_size=None):
        if not self.recurrent:
            return None
        # Hidden: (1, n_agents, hidden_size) for single-step inference
        n = batch_size if batch_size is not None else self.n_agents
        return torch.zeros(1, n, self.hidden_size, device=self.device)

    def select_actions(self, all_obs, hidden=None):
        """
        Select actions for all agents.
        all_obs: (n_agents, C, ny, obs_width) tensor
        Returns: (n_agents, 1) numpy array [, hidden if recurrent]
        """
        with torch.no_grad():
            if self.recurrent:
                actions, hidden = self.actor(all_obs, hidden)
                actions = actions.cpu().numpy()
            else:
                actions = self.actor(all_obs).cpu().numpy()
        if self.recurrent:
            return actions, hidden
        return actions

    def update(self, batch):
        """
        Update actor and critic.
        batch: dict with keys obs, next_obs, acts, prev_acts, rews, done
        """
        if self.recurrent:
            return self._update_recurrent(batch)
        return self._update_feedforward(batch)

    def _update_feedforward(self, batch):
        obs = batch['obs']           # (B, n_agents, C, ny, obs_w)
        acts = batch['acts']         # (B, n_agents, 1)
        prev_acts = batch['prev_acts']
        rews = batch['rews']         # (B, n_agents)
        next_obs = batch['next_obs']
        done = batch['done']         # (B, n_agents)
        B = obs.size(0)
        amp_dtype = torch.float16 if self.use_amp else torch.float32

        # --- Critic update ---
        with torch.no_grad():
            next_obs_flat = next_obs.view(B * self.n_agents, *next_obs.shape[2:])
            next_acts_flat = self.actor_target(next_obs_flat)
            next_acts = next_acts_flat.view(B, self.n_agents, 1)

            next_state = self._obs_to_full_state(next_obs)
            target_q = self.critic_target(next_state, next_acts)
            mean_rew = rews.mean(dim=1, keepdim=True)
            done_flag = done[:, 0:1]
            target_val = mean_rew + self.gamma * (1.0 - done_flag) * target_q

        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=amp_dtype):
            state = self._obs_to_full_state(obs)
            current_q = self.critic(state, acts)
            critic_loss = F.mse_loss(current_q, target_val)

        self.critic_optimizer.zero_grad()
        self.scaler.scale(critic_loss).backward()
        self.scaler.unscale_(self.critic_optimizer)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.gradient_clip)
        self.scaler.step(self.critic_optimizer)

        # --- Actor update ---
        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=amp_dtype):
            obs_flat = obs.view(B * self.n_agents, *obs.shape[2:])
            new_acts_raw = self.actor(obs_flat)
            new_acts_raw = new_acts_raw.view(B, self.n_agents, 1)

            if self.diff_zero_mean:
                new_acts = new_acts_raw - new_acts_raw.mean(dim=1, keepdim=True)
                z_loss = zero_mean_loss(new_acts_raw.squeeze(-1))
            else:
                new_acts = new_acts_raw
                z_loss = zero_mean_loss(new_acts.squeeze(-1))

            state_new = self._obs_to_full_state(obs)
            q_loss = -self.critic(state_new, new_acts).mean()
            t_loss = temporal_smoothness_loss(new_acts.squeeze(-1), prev_acts.squeeze(-1))
            s_loss = spatial_smoothness_loss(new_acts.squeeze(-1))
            e_loss = action_energy_loss(new_acts.squeeze(-1))

            actor_loss = q_loss + self.lambda_temporal * t_loss + self.lambda_spatial * s_loss + self.lambda_zero * z_loss + self.lambda_energy * e_loss

        self.actor_optimizer.zero_grad()
        self.scaler.scale(actor_loss).backward()
        self.scaler.unscale_(self.actor_optimizer)
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.gradient_clip)
        self.scaler.step(self.actor_optimizer)

        self.scaler.update()

        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)

        return critic_loss.item(), actor_loss.item(), {
            'q_loss': q_loss.item(), 'temporal': t_loss.item(),
            'spatial': s_loss.item(), 'zero_mean': z_loss.item()
        }

    def _update_recurrent(self, batch):
        """Update with sequence batches for recurrent actor."""
        # batch: obs (B,T,n_agents,C,ny,obs_w), acts (B,T,n_agents,1), etc.
        obs = batch['obs']
        acts = batch['acts']
        prev_acts = batch['prev_acts']
        rews = batch['rews']          # (B, T, n_agents)
        next_obs = batch['next_obs']
        done = batch['done']          # (B, T, n_agents)
        mask = batch['mask']          # (B, T)
        B, T = obs.shape[:2]
        amp_dtype = torch.float16 if self.use_amp else torch.float32

        # --- Critic update (feed-forward per timestep) ---
        obs_cr = obs.reshape(B * T, self.n_agents, *obs.shape[3:])
        acts_cr = acts.reshape(B * T, self.n_agents, 1)
        next_obs_cr = next_obs.reshape(B * T, self.n_agents, *next_obs.shape[3:])
        rews_cr = rews.reshape(B * T, self.n_agents)
        done_cr = done.reshape(B * T, self.n_agents)
        mask_flat = mask.reshape(B * T)

        with torch.no_grad():
            nobs_flat = next_obs_cr.reshape(B * T * self.n_agents, *next_obs.shape[3:])
            nacts_flat, _ = self.actor_target(nobs_flat)
            next_acts = nacts_flat.view(B * T, self.n_agents, 1)

            next_state = self._obs_to_full_state(next_obs_cr)
            target_q = self.critic_target(next_state, next_acts)
            mean_rew = rews_cr.mean(dim=1, keepdim=True)
            done_flag = done_cr[:, 0:1]
            target_val = mean_rew + self.gamma * (1.0 - done_flag) * target_q

        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=amp_dtype):
            state = self._obs_to_full_state(obs_cr)
            current_q = self.critic(state, acts_cr)
            critic_loss = ((current_q - target_val) ** 2 * mask_flat.unsqueeze(1)).sum() / mask_flat.sum().clamp(min=1)

        self.critic_optimizer.zero_grad()
        self.scaler.scale(critic_loss).backward()
        self.scaler.unscale_(self.critic_optimizer)
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.gradient_clip)
        self.scaler.step(self.critic_optimizer)

        # --- Actor update (recurrent over sequence, all agents batched) ---
        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=amp_dtype):
            obs_ag = obs.permute(0, 2, 1, 3, 4, 5).reshape(B * self.n_agents, T, *obs.shape[3:])
            new_acts_ag, _ = self.actor(obs_ag, None)  # (B*n_agents, T, 1)
            new_acts_raw = new_acts_ag.view(B, self.n_agents, T, 1).permute(0, 2, 1, 3)  # (B, T, n_agents, 1)

            actor_mask = mask.clone()
            actor_mask[:, :self.burn_in] = 0.0
            valid = actor_mask.sum().clamp(min=1)

            if self.diff_zero_mean:
                new_acts = new_acts_raw - new_acts_raw.mean(dim=2, keepdim=True)
                z_loss = zero_mean_loss(new_acts_raw.reshape(B * T, self.n_agents))
            else:
                new_acts = new_acts_raw
                z_loss = zero_mean_loss(new_acts.reshape(B * T, self.n_agents))

            new_acts_bt = new_acts.reshape(B * T, self.n_agents, 1)
            state_new = self._obs_to_full_state(obs_cr).detach()
            q_per_step = -self.critic(state_new, new_acts_bt).reshape(B, T)
            q_loss = (q_per_step * actor_mask).sum() / valid

            t_loss = temporal_smoothness_loss(
                new_acts.reshape(B * T, self.n_agents),
                prev_acts.reshape(B * T, self.n_agents)
            )
            s_loss = spatial_smoothness_loss(new_acts.reshape(B * T, self.n_agents))
            e_loss = action_energy_loss(new_acts.reshape(B * T, self.n_agents))

            actor_loss = q_loss + self.lambda_temporal * t_loss + self.lambda_spatial * s_loss + self.lambda_zero * z_loss + self.lambda_energy * e_loss

        self.actor_optimizer.zero_grad()
        self.scaler.scale(actor_loss).backward()
        self.scaler.unscale_(self.actor_optimizer)
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.gradient_clip)
        self.scaler.step(self.actor_optimizer)

        self.scaler.update()

        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)

        return critic_loss.item(), actor_loss.item(), {
            'q_loss': q_loss.item(), 'temporal': t_loss.item(),
            'spatial': s_loss.item(), 'zero_mean': z_loss.item()
        }

    def _obs_to_full_state(self, obs):
        """
        Approximate full state from agent observations.
        obs: (B, n_agents, C, ny, obs_w) -> (B, C, ny, nx) by tiling center portions.
        """
        B = obs.size(0)
        C = obs.size(2)
        seg_width = self.nx // self.n_agents
        halo = (self.obs_width - seg_width) // 2
        state = torch.zeros(B, C, self.ny, self.nx, device=obs.device)
        for k in range(self.n_agents):
            x_start = k * seg_width
            state[:, :, :, x_start:x_start + seg_width] = obs[:, k, :, :, halo:halo + seg_width]
        return state

    def _soft_update(self, source, target):
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.copy_((1 - self.tau) * tp.data + self.tau * sp.data)

    def state_dict(self):
        return {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
        }

    def load_state_dict(self, sd):
        self.actor.load_state_dict(sd['actor'])
        self.critic.load_state_dict(sd['critic'])
        self.actor_target.load_state_dict(sd['actor_target'])
        self.critic_target.load_state_dict(sd['critic_target'])
        self.actor_optimizer.load_state_dict(sd['actor_optimizer'])
        self.critic_optimizer.load_state_dict(sd['critic_optimizer'])
