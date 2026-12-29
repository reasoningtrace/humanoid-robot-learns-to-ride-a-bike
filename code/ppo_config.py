"""Instellingen van het leeralgoritme (PPO uit rsl_rl) en het laden van een model."""
import torch


def instellingen(rondes, stappen, zaad):
    """Twee kleine netwerken van 64 bij 64: een dat kiest en een dat inschat hoe goed het gaat."""
    netwerk = dict(
        class_name="rsl_rl.models:MLPModel",
        hidden_dims=[64, 64],
        activation="elu",
        obs_normalization=False,
    )
    toeval = {"class_name": "GaussianDistribution", "init_std": 0.5, "std_type": "scalar"}
    return dict(
        num_steps_per_env=stappen,
        save_interval=10**9,                 # train.py bewaart de modellen zelf
        seed=zaad,
        logger={"class_name": "tensorboard"},
        obs_groups={"actor": ["actor"], "critic": ["actor"]},
        check_for_nan=True,
        actor={**netwerk, "distribution_cfg": toeval},
        critic=dict(netwerk),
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


def laad_netwerk(omgeving, pad):
    """Bouw het netwerk op en vul het met de bewaarde gewichten."""
    from rsl_rl.runners import OnPolicyRunner

    runner = OnPolicyRunner(omgeving, instellingen(1, 8, 1), None, omgeving.device)
    netwerk = runner.alg.get_policy()
    bewaard = torch.load(pad, map_location=omgeving.device, weights_only=True)
    netwerk.load_state_dict(bewaard["actor"])
    netwerk.eval()
    return netwerk
