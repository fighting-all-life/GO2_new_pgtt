"""Stateful PGTT observation stressors used in simulation."""
import jax
import jax.numpy as jp


def refresh_map(scan, cached, elapsed, key):
    """Refresh at one fifth of control rate, keeping a 3 by 3 patch from last map."""
    row_key, col_key = jax.random.split(key)
    row = jax.random.randint(row_key, (), 0, scan.shape[0] - 2)
    col = jax.random.randint(col_key, (), 0, scan.shape[1] - 2)
    rows = jp.arange(scan.shape[0])[:, None] - row
    cols = jp.arange(scan.shape[1])[None, :] - col
    patch = (rows >= 0) & (rows < 3) & (cols >= 0) & (cols < 3)
    return jp.where((elapsed % 5 == 0) & ~patch, scan, cached)


def imu_reading(gyro, gravity, bias, dt, key):
    bias = jp.clip(bias + .01 * jp.sqrt(dt) * jax.random.normal(key, (3,)), -.10, .10)
    angle = jp.deg2rad(2.)
    gx, gy, gz = gravity
    gravity = jp.array([gx, gy*jp.cos(angle)-gz*jp.sin(angle),
                        gy*jp.sin(angle)+gz*jp.cos(angle)])
    return gyro + bias, gravity, bias
