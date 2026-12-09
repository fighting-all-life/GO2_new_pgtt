"""Terrain rise along a Go2 foot's predicted swing segment (world coordinates)."""
from jax import lax
import jax.numpy as jp


def path_rise(scan, feet, command, yaw, frequency):
    points = scan.reshape(-1, 3)
    c, s = jp.cos(yaw), jp.sin(yaw)
    displacement = jp.array([c*command[0] - s*command[1],
                             s*command[0] + c*command[1]]) / frequency
    delta = points[None, :, :2] - feet[:, None, :2]
    fraction = jp.clip((delta * displacement).sum(-1) /
                       jp.maximum(displacement @ displacement, 1e-8), 0, 1)
    distance_sq = jp.sum((delta - fraction[..., None]*displacement)**2, axis=-1)
    # Second-highest sample rejects an isolated high ray. The radius spans
    # adjacent samples on the 10 cm grid.
    rise = points[None, :, 2] - (feet[:, None, 2] - .0175)
    heights = jp.where(distance_sq <= .115**2, rise, 0.)
    largest, _ = lax.top_k(heights, 2)
    return jp.clip(largest[:, 1], 0., .15)
