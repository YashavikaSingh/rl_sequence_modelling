# Decision Transformer with Hugging Face and D4RL Dataset
# Install: pip install transformers torch gym d4rl tqdm numpy matplotlib

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from transformers import DecisionTransformerModel, DecisionTransformerConfig
import gym

# ======================================
# 1. Load D4RL Dataset
# ======================================
print("="*60)
print("LOADING D4RL DATASET")
print("="*60)

# Try MuJoCo first (matches pre-trained model: state_dim=11, act_dim=3)
env_name = None
data = None
env = None

# List of MuJoCo Hopper variants to try (all have state_dim=11, act_dim=3)
mujoco_hopper_variants = [
    "hopper-medium-v2",
    "hopper-expert-v2", 
    "hopper-medium-replay-v2",
    "hopper-medium-expert-v2",
    "hopper-random-v2"
]

mujoco_loaded = False
try:
    import d4rl
    print("D4RL-MuJoCo found. Trying MuJoCo Hopper variants...")
    mujoco_errors = []
    for variant in mujoco_hopper_variants:
        try:
            print(f"  Attempting: {variant}...", end=" ", flush=True)
            test_env = gym.make(variant)
            test_data = test_env.get_dataset()
            # Verify dimensions match pre-trained model
            test_states = test_data["observations"]
            if test_states.shape[1] == 11:  # Pre-trained model expects state_dim=11
                env = test_env
                data = test_data
                env_name = variant
                print(f"✓ Success! (state_dim={test_states.shape[1]}, act_dim={test_data['actions'].shape[1]})")
                mujoco_loaded = True
                break
            else:
                print(f"✗ Wrong dimensions (state_dim={test_states.shape[1]}, expected 11)")
                test_env.close()
        except Exception as e:
            error_msg = str(e)
            print(f"✗ Failed: {error_msg[:60]}")
            mujoco_errors.append(f"{variant}: {error_msg[:60]}")
            if 'test_env' in locals():
                try:
                    test_env.close()
                except:
                    pass
            continue
    
    if not mujoco_loaded:
        print(f"\n⚠ All {len(mujoco_hopper_variants)} MuJoCo variants failed.")
        print("  Common issues:")
        print("    - MuJoCo not installed: pip install mujoco")
        print("    - Missing license file")
        print("    - Environment not registered")
        if mujoco_errors:
            print(f"  First error: {mujoco_errors[0]}")
        
except ImportError:
    print("⚠ D4RL-MuJoCo not installed.")
    print("  Install with: pip install d4rl")
    print("  Note: MuJoCo requires additional setup. See: https://github.com/Farama-Foundation/D4RL")
    mujoco_loaded = False
except Exception as e:
    print(f"⚠ Unexpected error loading MuJoCo: {type(e).__name__}: {e}")
    mujoco_loaded = False

# Fallback to PyBullet if MuJoCo failed
if not mujoco_loaded:
    print("\n" + "="*60)
    print("FALLING BACK TO PYBULLET (will adapt to match pre-trained model)")
    print("="*60)
    try:
        import d4rl_pybullet
        env_name = "hopper-bullet-mixed-v0"
        print(f"Loading: {env_name}")
        env = gym.make(env_name)
        data = env.get_dataset()
        print(f"✓ Successfully loaded: {env_name}")
        
        # Check dimensions
        original_states = data["observations"]
        if original_states.shape[1] == 15:
            print(f"\n  ⚠ PyBullet has state_dim=15 (pre-trained model expects state_dim=11)")
            print("  Adapting PyBullet states to match pre-trained model dimensions...")
            
            # Option 1: Use first 11 dimensions (assuming they're similar to MuJoCo)
            # Option 2: Use PCA to project to 11 dimensions
            # We'll use Option 1 for simplicity (first 11 dims)
            USE_PCA = True  # Set to True to use PCA instead
            
            if USE_PCA:
                from sklearn.decomposition import PCA
                print("  Using PCA to project from 15 to 11 dimensions...")
                pca = PCA(n_components=11)
                states_15d = original_states
                states_11d = pca.fit_transform(states_15d)
                print(f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")
            else:
                print("  Using first 11 dimensions (assuming similarity to MuJoCo states)...")
                states_11d = original_states[:, :11]
            
            # Replace states in data dict
            data["observations"] = states_11d
            print(f"  ✓ Adapted states from shape {original_states.shape} to {states_11d.shape}")
            print("  Now compatible with pre-trained model (state_dim=11, act_dim=3)")
    except (ImportError, Exception) as e2:
        print(f"\n⚠ Could not load PyBullet either: {e2}")
        print("\n" + "="*60)
        print("USING SYNTHETIC DATA (matches pre-trained model dimensions)")
        print("="*60)
        print("Creating synthetic Hopper trajectories with state_dim=11, act_dim=3")
        print("This allows using the pre-trained Hugging Face model.")
        
        # Generate synthetic data matching MuJoCo Hopper dimensions
        np.random.seed(42)
        state_dim, act_dim = 11, 3
        trajectories = []
        for _ in range(200):  # 200 synthetic episodes
            episode_len = np.random.randint(50, 300)
            episode = {
                "states": np.random.randn(episode_len, state_dim).tolist(),
                "actions": np.random.randn(episode_len, act_dim).tolist(),
                "rewards": np.random.randn(episode_len).tolist()
            }
            trajectories.append(episode)
        
        # Create arrays for compatibility
        all_states = np.concatenate([np.array(t["states"]) for t in trajectories])
        all_actions = np.concatenate([np.array(t["actions"]) for t in trajectories])
        states = all_states
        actions = all_actions
        rewards = np.concatenate([np.array(t["rewards"]) for t in trajectories])
        dones = np.zeros(len(states), dtype=bool)
        # Set done=True at episode boundaries
        idx = 0
        for traj in trajectories:
            idx += len(traj["states"])
            if idx < len(dones):
                dones[idx - 1] = True
        
        print(f"✓ Generated {len(trajectories)} synthetic trajectories")
        print(f"  State dimension: {state_dim}, Action dimension: {act_dim}")
        print("  Note: This is synthetic data for demonstration purposes.")
        print("  For real results, you would need actual D4RL MuJoCo datasets.")
        
        # Skip to trajectory creation
        env_name = "synthetic-hopper"
        data = None  # We'll skip the data loading section

if env_name is None:
    raise RuntimeError("Failed to load any dataset")

# Load data if not using synthetic
if data is not None:
    states = data["observations"]
    actions = data["actions"]
    rewards = data["rewards"]
    dones = data["terminals"]
    
    # Create episode trajectories
else:
    # Synthetic data trajectories already created above
    pass

# Create episode trajectories (if not already created for synthetic)
if 'trajectories' not in locals() or len(trajectories) == 0:
    trajectories = []
    episode = {"states": [], "actions": [], "rewards": []}
    for i in range(len(states)):
        episode["states"].append(states[i])
        episode["actions"].append(actions[i])
        episode["rewards"].append(rewards[i])
        if dones[i]:
            trajectories.append(episode)
            episode = {"states": [], "actions": [], "rewards": []}

if data is not None:
    print(f"Loaded {len(trajectories)} trajectories from D4RL dataset")
else:
    print(f"Using {len(trajectories)} synthetic trajectories")
print(f"State dimension: {states.shape[1]}")
print(f"Action dimension: {actions.shape[1]}")

state_dim = states.shape[1]
act_dim = actions.shape[1]

# ======================================
# 2. Load or Create Decision Transformer Model
# ======================================
print("\n" + "="*60)
print("LOADING DECISION TRANSFORMER MODEL")
print("="*60)

# Option: Use pre-trained model or create new one
USE_PRETRAINED = True  # Set to False to train from scratch
USING_PRETRAINED_MODEL = False  # Will be set to True if we successfully load a matching pre-trained model

if USE_PRETRAINED:
    print("Attempting to load pre-trained model from Hugging Face...")
    model_name = "edbeeching/decision-transformer-gym-hopper-expert"
    try:
        pretrained_model = DecisionTransformerModel.from_pretrained(model_name)
        pretrained_config = pretrained_model.config
        
        # Check if dimensions match
        if (pretrained_config.state_dim == state_dim and 
            pretrained_config.act_dim == act_dim):
            model = pretrained_model
            config = pretrained_config
            USING_PRETRAINED_MODEL = True
            print(f"✓ Loaded: {model_name} (dimensions match)")
        else:
            print(f"⚠ Pre-trained model dimensions don't match dataset:")
            print(f"  Pre-trained: state_dim={pretrained_config.state_dim}, act_dim={pretrained_config.act_dim}")
            print(f"  Dataset: state_dim={state_dim}, act_dim={act_dim}")
            print("  Creating new model with correct dimensions...")
            config = DecisionTransformerConfig(
                state_dim=state_dim,
                act_dim=act_dim,
                hidden_size=128,
                max_ep_len=1000,
                action_tanh=True,
                vocab_size=1,
                n_positions=1024,
                n_layer=3,
                n_head=1,
            )
            model = DecisionTransformerModel(config)
            print("✓ Model created with dataset dimensions")
    except Exception as e:
        print(f"⚠ Could not load pre-trained model: {e}")
        print("  Creating new model...")
        config = DecisionTransformerConfig(
            state_dim=state_dim,
            act_dim=act_dim,
            hidden_size=128,
            max_ep_len=1000,
            action_tanh=True,
            vocab_size=1,
            n_positions=1024,
            n_layer=3,
            n_head=1,
        )
        model = DecisionTransformerModel(config)
        print("✓ Model created")
else:
    print("Creating new model...")
    config = DecisionTransformerConfig(
        state_dim=state_dim,
        act_dim=act_dim,
        hidden_size=128,
        max_ep_len=1000,
        action_tanh=True,
        vocab_size=1,
        n_positions=1024,
        n_layer=3,
        n_head=1,
    )
    model = DecisionTransformerModel(config)
    print("✓ Model created")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
print(f"Using device: {device}")

# ======================================
# 3. Helper Functions
# ======================================
def get_batch(batch_size=32, seq_len=20, max_ep_len=1000):
    """Sample random sequences from trajectories"""
    valid_trajectories = [t for t in trajectories if len(t["states"]) >= seq_len]
    if len(valid_trajectories) == 0:
        raise ValueError(f"No trajectories with length >= {seq_len}")
    
    batch_states, batch_actions, batch_rewards, batch_rtgs = [], [], [], []
    batch_timesteps = []
    
    for _ in range(batch_size):
        traj = np.random.choice(valid_trajectories)
        max_start = len(traj["states"]) - seq_len
        si = np.random.randint(0, max_start + 1)
        
        s = np.array(traj["states"][si:si + seq_len])
        a = np.array(traj["actions"][si:si + seq_len])
        r = np.array(traj["rewards"][si:si + seq_len])
        rtg = np.flip(np.cumsum(np.flip(r)))[:, None]  # return-to-go
        
        batch_states.append(s)
        batch_actions.append(a)
        batch_rewards.append(r[:, None])  # Add dimension for embedding
        batch_rtgs.append(rtg)
        # Use relative timesteps (0 to seq_len-1) and clamp to max_ep_len
        # This ensures timesteps stay within the embedding range
        relative_timesteps = np.arange(seq_len)
        # Clamp to max_ep_len - 1 to avoid index errors
        relative_timesteps = np.clip(relative_timesteps, 0, max_ep_len - 1)
        batch_timesteps.append(relative_timesteps)
    
    return (
        torch.tensor(np.array(batch_states), dtype=torch.float32),
        torch.tensor(np.array(batch_actions), dtype=torch.float32),
        torch.tensor(np.array(batch_rewards), dtype=torch.float32),
        torch.tensor(np.array(batch_rtgs), dtype=torch.float32),
        torch.tensor(np.array(batch_timesteps), dtype=torch.long),
    )

def get_attention_mask(seq_len):
    """Generate causal attention mask for visualization"""
    mask = torch.triu(torch.ones(seq_len * 3, seq_len * 3)) == 1
    mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, 0.0)
    # Convert to visualization format (0 = blocked, 1 = can attend)
    viz_mask = (mask == 0.0).float()
    return viz_mask.cpu().numpy()

# ======================================
# 4. Training (if not using pre-trained)
# ======================================
losses = []

# Train if we're not using a pre-trained model (or if dimensions didn't match)
if not USING_PRETRAINED_MODEL:
    print("\n" + "="*60)
    print("TRAINING MODEL")
    print("="*60)
    
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.MSELoss()
    
    print("Training...")
    for step in tqdm(range(2000)):
        s, a, r, rtg, timesteps = get_batch(max_ep_len=config.max_ep_len)
        s, a, r, rtg, timesteps = s.to(device), a.to(device), r.to(device), rtg.to(device), timesteps.to(device)
        attention_mask = torch.ones(s.shape[0], s.shape[1]).to(device)
        
        outputs = model(
            states=s,
            actions=a,
            rewards=r,
            returns_to_go=rtg,
            timesteps=timesteps,
            attention_mask=attention_mask,
            return_dict=True
        )
        
        # Predictions are shifted, so we compare with actions
        loss = loss_fn(outputs.action_preds, a)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if step % 200 == 0:
            print(f"Step {step}: loss = {loss.item():.4f}")
else:
    print("\nUsing pre-trained model (skipping training)")

# ======================================
# 5. Visualizations and Analysis
# ======================================
print("\n" + "="*60)
print("VISUALIZATIONS AND ANALYSIS")
print("="*60)

# Get a sample for visualization
s, a, r, rtg, timesteps = get_batch(batch_size=1, seq_len=20, max_ep_len=config.max_ep_len)
s, a, r, rtg, timesteps = s.to(device), a.to(device), r.to(device), rtg.to(device), timesteps.to(device)
attention_mask = torch.ones(s.shape[0], s.shape[1]).to(device)

with torch.no_grad():
    outputs = model(
        states=s,
        actions=a,
        rewards=r,
        returns_to_go=rtg,
        timesteps=timesteps,
        attention_mask=attention_mask,
        return_dict=True
    )

# Convert to numpy for visualization
s_np = s[0].cpu().numpy()
a_np = a[0].cpu().numpy()
rtg_np = rtg[0].cpu().numpy().flatten()
preds_np = outputs.action_preds[0].cpu().numpy()

print(f"\nSample trajectory:")
print(f"  States shape: {s_np.shape}")
print(f"  Actions shape: {a_np.shape}")
print(f"  RTG shape: {rtg_np.shape}")
print(f"  Predicted actions shape: {preds_np.shape}")

# 1. Visualize Attention Mask
print("\n1. ATTENTION MASK VISUALIZATION")
print("   (Shows which tokens can attend to which - causal masking)")
seq_len = s.shape[1]
attn_mask = get_attention_mask(seq_len)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Attention mask
im1 = axes[0].imshow(attn_mask, cmap='Blues', aspect='auto')
axes[0].set_title('Causal Attention Mask\n(White=can attend, Dark=blocked)', fontsize=12)
axes[0].set_xlabel('Key Position (token index)')
axes[0].set_ylabel('Query Position (token index)')
axes[0].set_xticks(range(0, attn_mask.shape[1], 5))
axes[0].set_yticks(range(0, attn_mask.shape[0], 5))
plt.colorbar(im1, ax=axes[0])

# Loss curve (if trained)
if losses:
    axes[1].plot(losses, alpha=0.7, linewidth=1)
    axes[1].set_title('Training Loss Curve', fontsize=12)
    axes[1].set_xlabel('Training Step')
    axes[1].set_ylabel('MSE Loss')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_yscale('log')
else:
    axes[1].text(0.5, 0.5, 'Using Pre-trained Model\n(No training loss available)', 
                 ha='center', va='center', fontsize=12, transform=axes[1].transAxes)
    axes[1].set_title('Training Loss Curve', fontsize=12)

plt.tight_layout()
plt.savefig('dt_visualizations_hf.png', dpi=150, bbox_inches='tight')
print("   Saved: dt_visualizations_hf.png (attention mask + loss curve)")

# 2. Action Predictions vs Ground Truth
print("\n2. ACTION PREDICTIONS vs GROUND TRUTH")
fig, axes = plt.subplots(a_np.shape[1], 1, figsize=(12, 4 * a_np.shape[1]))
if a_np.shape[1] == 1:
    axes = [axes]

for dim in range(a_np.shape[1]):
    axes[dim].plot(a_np[:, dim], 'o-', label='Ground Truth', alpha=0.7, linewidth=2)
    axes[dim].plot(preds_np[:, dim], 's-', label='Predicted', alpha=0.7, linewidth=2)
    axes[dim].set_title(f'Action Dimension {dim+1} - Predictions vs Ground Truth', fontsize=12)
    axes[dim].set_xlabel('Time Step')
    axes[dim].set_ylabel('Action Value')
    axes[dim].legend()
    axes[dim].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('dt_actions_hf.png', dpi=150, bbox_inches='tight')
print("   Saved: dt_actions_hf.png (action predictions)")

# 3. Return-to-Go (RTG) visualization
print("\n3. RETURN-TO-GO (RTG) VISUALIZATION")
print("   RTG represents the cumulative future reward the model should achieve")
fig, ax = plt.subplots(1, 1, figsize=(10, 5))
ax.plot(rtg_np, 'g-', linewidth=2, marker='o', markersize=4)
ax.set_title('Return-to-Go (RTG) Over Time', fontsize=12)
ax.set_xlabel('Time Step')
ax.set_ylabel('Cumulative Future Reward')
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('dt_rtg_hf.png', dpi=150, bbox_inches='tight')
print("   Saved: dt_rtg_hf.png (return-to-go)")

# 4. Print attention mask details
print("\n4. ATTENTION MASK DETAILS")
print(f"   Mask shape: {attn_mask.shape}")
print(f"   Sequence length: {seq_len}")
print(f"   Total tokens (RTG + State + Action): {seq_len * 3}")
print(f"   Pattern: Causal (each token can only see previous tokens)")
print(f"   White areas: Tokens that can attend to each other")
print(f"   Dark areas: Tokens that are masked (blocked)")

# 5. Model performance summary
print("\n5. MODEL PERFORMANCE SUMMARY")
mse_per_step = np.mean((a_np - preds_np) ** 2, axis=1)
if losses:
    print(f"   Final training loss: {losses[-1]:.6f}")
else:
    print(f"   Using pre-trained model (no training loss)")
print(f"   Average prediction error (MSE): {np.mean(mse_per_step):.6f}")
print(f"   Max prediction error: {np.max(mse_per_step):.6f}")
print(f"   Min prediction error: {np.min(mse_per_step):.6f}")

print(f"\nVisualization files saved:")
print(f"  - dt_visualizations_hf.png (attention mask + loss)")
print(f"  - dt_actions_hf.png (action predictions)")
print(f"  - dt_rtg_hf.png (return-to-go)")
print("\nDone!")

