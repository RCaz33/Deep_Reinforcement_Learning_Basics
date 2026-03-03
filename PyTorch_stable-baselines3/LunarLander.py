#parameters
#https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html
#https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html


#%% Install dependencies
import subprocess
import sys
    
def install(package):
    subprocess.check_call([sys.executable, "-m", "pip", "install", package])
  
install("gymnasium[box2d]") # Contains the LunarLander-v2 environment.
install("stable-baselines3[extra]") # The deep reinforcement learning library.
install("huggingface_sb3") # Additional code for Stable-baselines3 to load and upload models from the Hugging Face Hub.
install("optuna") # Hyperoptimization

video_setup = """
!sudo apt-get update
!sudo apt-get install -y python3-opengl
!apt install ffmpeg
!apt install xvfb
!pip3 install pyvirtualdisplay
"""

#%% virtual display of agent behaviour
from pyvirtualdisplay import Display

virtual_display = Display(visible=0, size=(1400, 900))
virtual_display.start()


#%% import librairies
import gymnasium

from huggingface_sb3 import load_from_hub, package_to_hub
from huggingface_hub import notebook_login # To log to our Hugging Face account to be able to upload models to the Hub.

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor


#%% Create an environment with gym.make("<name_of_the_environment>")
env = gym.make("LunarLander-v3")
env.reset()
print("_____OBSERVATION SPACE_____ \n")
print("Observation Space Shape", env.observation_space.shape)
print("Sample observation", env.observation_space.sample()) # Get a random observation

print("\n _____ACTION SPACE_____ \n")
print("Action Space Shape", env.action_space.n)
print("Action Space Sample", env.action_space.sample()) # Take a random action

#%% Create a vectorized environment
env = make_vec_env('LunarLander-v3', n_envs=16)


#%% Optuna Hyperparameter Optimization for PPO on LunarLanderContinuous-v2


import optuna
import numpy as np
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env

# ── Config ────────────────────────────────────────────────────────────────────
ENV_ID        = "LunarLander-v3"   
N_TRIALS      = 10
TRAIN_STEPS   = 200_000            # steps per trial (small to go faster)
EVAL_EPISODES = 10
SEED          = 42

# ── Baseline (tutorial) ───────────────────────────────────────────────────────
BASELINE = dict(
    n_steps    = 1024,
    batch_size = 64,
    n_epochs   = 4,
    gamma      = 0.999,
    gae_lambda = 0.98,
    ent_coef   = 0.01,
)


def sample_ppo_params(trial: optuna.Trial) -> dict:
    """
    Search space designed around the tutorial baseline.
    Ranges are tight enough to be meaningful in 10 trials yet wide
    enough to find improvements.
    """
    n_steps = trial.suggest_categorical("n_steps", [512, 1024, 2048])    # n_steps: powers-of-two ladder around 1024
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])    # batch_size must divide n_steps evenly
    batch_size = min(batch_size, n_steps)    # safety clamp
    n_epochs = trial.suggest_int("n_epochs", 3, 10)    # n_epochs: small int around 4
    gamma = trial.suggest_float("gamma", 0.99, 0.9999, log=True)    # gamma: very high values work well for lunar lander (long horizon)
    gae_lambda = trial.suggest_float("gae_lambda", 0.9, 0.99)    # gae_lambda: controls bias/variance trade-off
    ent_coef = trial.suggest_float("ent_coef", 1e-4, 0.05, log=True) # ent_coef: encourages exploration; baseline 0.01 is already moderate
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 3e-4, log=True) # learning_rate: not in baseline but highly impactful

    return dict(
        n_steps       = n_steps,
        batch_size    = batch_size,
        n_epochs      = n_epochs,
        gamma         = gamma,
        gae_lambda    = gae_lambda,
        ent_coef      = ent_coef,
        learning_rate = learning_rate,
    )


def objective(trial: optuna.Trial) -> float:
    params = sample_ppo_params(trial)

    env = make_vec_env(ENV_ID, n_envs=4, seed=SEED)

    model = PPO(
        policy  = "MlpPolicy",
        env     = env,
        verbose = 0,
        seed    = SEED,
        **params,
    )

    model.learn(total_timesteps=TRAIN_STEPS)

    # Evaluate on a fresh (non-vectorised) env for clean scoring
    eval_env = gym.make(ENV_ID)
    mean_reward, std_reward = evaluate_policy(
        model, eval_env, n_eval_episodes=EVAL_EPISODES, deterministic=True
    )
    eval_env.close()
    env.close()

    print(f"\nTrial {trial.number:>2} | params: {params}")
    print(f"           | mean_reward={mean_reward:.1f}  std={std_reward:.1f}")

    return mean_reward


# ── Run study ─────────────────────────────────────────────────────────────────
sampler = optuna.samplers.TPESampler(seed=SEED)
study = optuna.create_study(
    direction = "maximize",
    sampler   = sampler,
    study_name= "ppo_lunarlander",
)

# Seed the first trial with the tutorial baseline so we always have a
# reference point and TPE can learn from it immediately.
study.enqueue_trial(BASELINE)

study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

# ── Results ───────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("BEST TRIAL")
print("=" * 60)
best = study.best_trial
print(f"  Value (mean reward): {best.value:.2f}")
print("  Params:")
for k, v in best.params.items():
    baseline_val = BASELINE.get(k, "N/A (new param)")
    print(f"    {k:<20} {v}   (baseline: {baseline_val})")

# ── Retrain final model with best params ──────────────────────────────────
print("\nRetraining final model with best params ...")
final_env = make_vec_env(ENV_ID, n_envs=4, seed=SEED)

final_model = PPO(
    policy  = "MlpPolicy",
    env     = final_env,
    verbose = 1,
    seed    = SEED,
    **best.params,
)
final_model.learn(total_timesteps=1e6)   # longer final run
final_model.save("ppo_lunarlander_best")
print("Saved -> ppo_lunarlander_best.zip")

final_env.close()

#%% Optuna Hyperparameter Optimization for DQN on LunarLander-v3  FAST MODE: tight ranges + parallel trials + short per-trial budget.


from optuna.samplers import TPESampler
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy

optuna.logging.set_verbosity(optuna.logging.WARNING)  # suppress per-trial noise

# ── Config ────────────────────────────────────────────────────────────────────
ENV_ID        = "LunarLander-v3"
N_TRIALS      = 20              # more trials since each is cheaper
N_JOBS        = 4               # parallel trial workers
TRAIN_STEPS   = 50_000          # enough to rank configs quickly
EVAL_EPISODES = 5               # fewer evals = faster scoring
SEED          = 42

# ── Baseline (RL Zoo tuned config) ───────────────────────────────────────────
BASELINE = dict(
    learning_rate        = 6.3e-4,
    batch_size           = 128,
    gamma                = 0.99,
    exploration_fraction = 0.12,
)

# ── Fixed hyperparameters ─────────────────────────────────────────────────────
FIXED = dict(
    buffer_size            = 50_000,   # well-established for this env
    learning_starts        = 1_000,    # let buffer fill before training
    train_freq             = 4,        # standard update frequency
    gradient_steps         = 1,        # one gradient step per env step
    tau                    = 1.0,      # hard target network update
    target_update_interval = 250,
    exploration_final_eps  = 0.1,
    max_grad_norm          = 10,        # standard clipping value
)


def sample_dqn_params(trial: optuna.Trial) -> dict:
    """
    Tight ranges centered on known-good values.
    Avoids wasting trials on clearly bad regions.

    1. learning_rate      — ±1 order of magnitude around 6.3e-4
    2. gamma              — upper range only; low gamma is known-bad here
    3. batch_size         — 3 candidates around 128
    4. exploration_fraction — narrow band; too short starves exploration
    """
    learning_rate = trial.suggest_float("learning_rate", 2e-4, 1e-3, log=True)

    gamma = trial.suggest_float("gamma", 0.98, 0.9999, log=True)

    batch_size = trial.suggest_categorical("batch_size", [64, 128, 256])

    exploration_fraction = trial.suggest_float("exploration_fraction", 0.10, 0.20)

    return dict(
        learning_rate        = learning_rate,
        gamma                = gamma,
        batch_size           = batch_size,
        exploration_fraction = exploration_fraction,
    )


def objective(trial: optuna.Trial) -> float:
    params = sample_dqn_params(trial)
    env = gym.make(ENV_ID)

    model = DQN(
        policy  = "MlpPolicy",
        env     = env,
        verbose = 0,
        seed    = SEED,
        **params,
        **FIXED,
    )
    model.learn(total_timesteps=TRAIN_STEPS)

    eval_env = gym.make(ENV_ID)
    mean_reward, _ = evaluate_policy(
        model, eval_env, n_eval_episodes=EVAL_EPISODES, deterministic=True
    )
    eval_env.close()
    env.close()

    return mean_reward


# ── Run study ─────────────────────────────────────────────────────────────────
study = optuna.create_study(
    direction  = "maximize",
    sampler    = TPESampler(seed=SEED, n_startup_trials=5),  # fewer random warmup trials
    study_name = "dqn_lunarlander_fast",
)

study.enqueue_trial(BASELINE)  # always benchmark against known-good first

study.optimize(
    objective,
    n_trials          = N_TRIALS,
    n_jobs            = N_JOBS,   # ← parallel workers
    show_progress_bar = True,
)

# ── Results ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("BEST TRIAL")
print("=" * 60)
best = study.best_trial
print(f"  Value (mean reward): {best.value:.2f}")
print("  Params:")
for k, v in best.params.items():
    print(f"    {k:<25} {v}   (baseline: {BASELINE.get(k, 'N/A')})")


#%%  Retrain final model with best params 
print("\nRetraining final model with best params ...")
final_env = gym.make(ENV_ID)

final_model = DQN(
    policy  = "MlpPolicy",
    env     = final_env,
    verbose = 1,
    seed    = SEED,
    **best.params,
    **FIXED,
)
final_model.learn(total_timesteps=1e6)
final_model.save("dqn_lunarlander_best")
print("Saved -> dqn_lunarlander_best.zip")

final_env.close()

#%% Ealuate model
eval_env = Monitor(gym.make("LunarLander-v3", render_mode='rgb_array'))
mean_reward, std_reward = evaluate_policy(final_model, eval_env, n_eval_episodes=10, deterministic=True)
print(f"mean_reward={mean_reward:.2f} +/- {std_reward}")


import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.env_util import make_vec_env

from huggingface_sb3 import package_to_hub

env_id = "LunarLander-v3"
model_architecture = "DQN"
repo_id = "RCaz/RL_training-LunarLander-v3" 
commit_message = "Upload DQN LunarLander-v3 best agent"

# Create the evaluation env and set the render_mode="rgb_array"
eval_env = DummyVecEnv([lambda: gym.make(env_id, render_mode="rgb_array")])
package_to_hub(model=final_model, # Trained model
               model_name="DQN_tuned_1e6_steps", # The name of our trained model
               model_architecture=model_architecture, # The model architecture we used: in our case PPO
               env_id=env_id, # Name of the environment
               eval_env=eval_env, # Evaluation Environment
               repo_id=repo_id, # id of the model repository from the Hugging Face Hub (repo_id = {organization}/{repo_name} for instance ThomasSimonini/ppo-LunarLander-v2
               commit_message=commit_message,
               token="hf_xxxxxxxxxxxxxxxxxxxxxxxx")
