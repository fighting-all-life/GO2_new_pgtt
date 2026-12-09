"""Choose gait parameters for the configured sensor and actuator interfaces."""
import numpy as np


def gait_parameters(config, heightmap_hz=50., actuator_delay_s=0.):
    if actuator_delay_s and not np.isclose(actuator_delay_s,.02):
        raise ValueError('The predictive drive was calibrated for one 20 ms control period.')
    if heightmap_hz <= 0:
        raise ValueError('The height map update rate must be positive.')
    current = np.array(config['params'])
    if actuator_delay_s:
        current = np.array(config.get('params_for_20ms_drive', current))
    if 'params_for_10hz_map' in config:
        # Interpolate according to the time between observed maps.
        weight = np.clip((1./heightmap_hz - .02)/.08, 0., 1.)
        if weight >= 1.:
            return np.array(config['params_for_10hz_map'])
        if weight > 0.:
            return current*(1.-weight) + weight*np.array(config['params_for_10hz_map'])
    return current
