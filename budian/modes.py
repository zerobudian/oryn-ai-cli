"""Mode defaults and observable workload intent; manual resource settings win."""

def gpu_target(config):
    if config.gpu_memory_utilization is not None:
        return config.gpu_memory_utilization
    return .92 if config.serving_mode == 'ultra' else .85


def host_reserve(config):
    if config.host_ram_reserve_gib is not None:
        return config.host_ram_reserve_gib
    return 4 if config.serving_mode == 'ultra' else 8


def resource_policy(config):
    return {'mode': config.serving_mode, 'gpu_memory_utilization_target': gpu_target(config),
            'host_ram_reserve_gib': host_reserve(config), 'minimum_gpu_reserve_gib': 2,
            'software_power_limit_applied': False,
            'engine_limits_hot_mutable': False}


def admission_recovery(config, ceiling):
    if not config.adaptive_admission:
        return None
    ultra = config.serving_mode == 'ultra'
    return {'healthy_windows': 2 if ultra else 3,
            'max_slots_per_step': max(1, ceiling // 8) if ultra else 1}


def concurrency_ceiling(config):
    if not config.adaptive_admission:
        return config.max_num_seqs
    if config.admission_max_concurrency is not None:
        return config.admission_max_concurrency
    if config.serving_mode == 'standard' and config.max_num_seqs >= 16:
        return max(1, config.max_num_seqs * 3 // 4)
    return config.max_num_seqs
