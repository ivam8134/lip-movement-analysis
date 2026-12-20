"""Lip landmark indices in MediaPipe's 478-point face mesh.

Each contour is ordered so it can be drawn as a closed polygon, going
clockwise from the left mouth corner (61 outer / 78 inner) along the
upper lip, then back along the lower lip.
"""

# Outer lip contour (20 points).
OUTER_LIP = [
    61, 185, 40, 39, 37, 0, 267, 269, 270, 409,   # upper, left -> right
    291, 375, 321, 405, 314, 17, 84, 181, 91, 146,  # lower, right -> left
]

# Inner lip contour (20 points), the edge of the mouth opening.
INNER_LIP = [
    78, 191, 80, 81, 82, 13, 312, 311, 310, 415,   # upper, left -> right
    308, 324, 318, 402, 317, 14, 87, 178, 88, 95,  # lower, right -> left
]

# Every lip point, outer then inner (40 points). Arrays returned by the
# tracker follow this order.
LIP_INDICES = OUTER_LIP + INNER_LIP

# A few named points, useful for the features step.
LEFT_CORNER = 61      # subject's right, image left
RIGHT_CORNER = 291
UPPER_OUTER_MID = 0
LOWER_OUTER_MID = 17
UPPER_INNER_MID = 13
LOWER_INNER_MID = 14
