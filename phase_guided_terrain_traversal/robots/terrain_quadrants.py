def foot_quadrants(heights, legacy=False):
    """Slice a robot-frame grid in FR, FL, RR, RL order, excluding center lines."""
    rows, cols = heights.shape
    front = (rows - 1) // 2
    left = front if legacy else (cols - 1) // 2
    return (heights[:front, left+1:], heights[:front, :left],
            heights[front+1:, left+1:], heights[front+1:, :left])
