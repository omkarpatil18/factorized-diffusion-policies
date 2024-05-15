import torch


def compositional_sample(
    condition_data,
    condition_mask,
    local_cond=None,
    global_cond=None,
    generator=None,
    base_policies=None,
    scheduler=None,
    # keyword arguments to scheduler.step
    **kwargs,
):
    assert base_policies is not None
    assert scheduler is not None

    trajectory = torch.randn(
        size=condition_data.shape,
        dtype=condition_data.dtype,
        device=condition_data.device,
        generator=generator,
    )

    # set step values
    scheduler.set_timesteps(scheduler.config.num_train_timesteps)

    for t in scheduler.timesteps:
        # 1. apply conditioning
        trajectory[condition_mask] = condition_data[condition_mask]

        # 2. predict model outputs
        outputs = []
        for policy in base_policies:
            outputs.append(
                policy.model(trajectory, t, local_cond=local_cond, global_cond=global_cond)
            )
        # 3. compute previous image: x_t -> x_t-1
        trajectory = scheduler.step(
            sum(outputs)/len(outputs), t, trajectory, generator=generator, **kwargs
        ).prev_sample

    # finally make sure conditioning is enforced
    trajectory[condition_mask] = condition_data[condition_mask]

    return trajectory
