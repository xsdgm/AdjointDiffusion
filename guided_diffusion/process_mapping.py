"""Shared differentiable density morphology in physical units.

Separable, fractional-pixel max/min offsets approximate a sidewall cross
section. Constant densities are preserved; this is a relaxed density model,
not an exact Euclidean signed-distance reconstruction.
"""
import math
import autograd.numpy as anp


def opening_three_pixels(values):
    """Flat 3x3 opening. Its thresholded sets are unions of 3x3 squares.

    This is a discrete square-footprint rule, not a Euclidean linewidth or
    minimum-gap guarantee. Extending with void treats exterior as cladding.
    """
    def neighborhood(x, combine):
        nx, ny = x.shape
        padded = anp.concatenate((anp.zeros((1, ny)), x, anp.zeros((1, ny))), axis=0)
        padded = anp.concatenate((anp.zeros((nx+2, 1)), padded, anp.zeros((nx+2, 1))), axis=1)
        result = padded[:nx, :ny]
        for i in range(3):
            for j in range(3):
                if i or j:
                    result = combine(result, padded[i:i+nx, j:j+ny])
        return result
    return neighborhood(neighborhood(values, anp.minimum), anp.maximum)


def offset_density(values, offset_um, dx_um, dy_um):
    if min(dx_um, dy_um) <= 0:
        raise ValueError("Pixel pitches must be positive")
    result = values
    expanding = offset_um >= 0
    combine = anp.maximum if expanding else anp.minimum
    for axis, pitch in enumerate((dx_um, dy_um)):
        distance = abs(float(offset_um)) / pitch
        whole = int(math.floor(distance))
        fraction = distance - whole
        for amount in [1.0] * whole + ([fraction] if fraction > 0 else []):
            # Edge replication avoids inventing a boundary outside the design.
            if axis == 0:
                before = anp.concatenate((result[:1, :], result[:-1, :]), axis=0)
                after = anp.concatenate((result[1:, :], result[-1:, :]), axis=0)
            else:
                before = anp.concatenate((result[:, :1], result[:, :-1]), axis=1)
                after = anp.concatenate((result[:, 1:], result[:, -1:]), axis=1)
            envelope = combine(result, combine(before, after))
            result = result + amount * (envelope - result)
    return result
