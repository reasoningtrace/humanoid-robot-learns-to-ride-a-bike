"""Settings of the learning algorithm (PPO from rsl_rl) and loading a model."""
import torch


def settings(rounds, steps, seed):
    """Two small 64 by 64 networks: one that chooses and one that estimates how well it is going."""
    network = dict(
        class_name="rsl_rl.models:MLPModel",
        hidden_dims=[64, 64],
        activation="elu",
        obs_normalization=False,
    )
    noise = {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"}
    return dict(
        num_steps_per_env=steps,
        save_interval=10**9,                 # train.py saves the models itself
        seed=seed,
        logger={"class_name": "tensorboard"},
        obs_groups={"actor": ["actor"], "critic": ["actor"]},
        check_for_nan=True,
        actor={**network, "distribution_cfg": noise},
        critic=dict(network),
        algorithm=dict(
            class_name="rsl_rl.algorithms:PPO",
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.002,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.015,
            max_grad_norm=1.0,
        ),
    )


def load_network(env, path):
    """Build the network and fill it with the saved weights."""
    from rsl_rl.runners import OnPolicyRunner

    runner = OnPolicyRunner(env, settings(1, 8, 1), None, env.device)
    network = runner.alg.get_policy()
    saved = torch.load(path, map_location=env.device, weights_only=True)
    network.load_state_dict(saved["actor"])
    network.eval()
    return network
