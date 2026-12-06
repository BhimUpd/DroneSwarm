import cv2
import numpy as np

# Actual concrete values instead of parameters
S = 200
rng = np.random.default_rng(42)

# Canvas and proportions
m = np.zeros((S, S), dtype=np.uint8)
t = max(5, int(0.055 * S))  # 11
cx = S // 2  # 100
head_r = int(0.075 * S)  # 15
head_y = int(0.17 * S)  # 34
neck_y = head_y + head_r  # 49
hip_y = int(0.56 * S)  # 112
sh_y = neck_y + int(0.05 * S)  # 59
arm_len, leg_len = 0.24 * S, 0.30 * S  # 48.0, 60.0

# Head and Torso
cv2.circle(m, (cx, head_y), head_r, 255, -1)
cv2.line(m, (cx, neck_y), (cx, hip_y), 255, int(t * 1.6))

# Right arm (0 = straight down)
a = np.deg2rad(rng.uniform(25, 150))
end = (int(cx + arm_len * np.sin(a)), int(sh_y + arm_len * np.cos(a)))
cv2.line(m, (cx, sh_y), end, 255, t)

# Left arm
a = np.deg2rad(-rng.uniform(25, 150))
end = (int(cx + arm_len * np.sin(a)), int(sh_y + arm_len * np.cos(a)))
cv2.line(m, (cx, sh_y), end, 255, t)

# Right leg
a = np.deg2rad(rng.uniform(8, 28))
end = (int(cx + leg_len * np.sin(a)), int(hip_y + leg_len * np.cos(a)))
cv2.line(m, (cx, hip_y), end, 255, t)

# Left leg
a = np.deg2rad(-rng.uniform(8, 28))
end = (int(cx + leg_len * np.sin(a)), int(hip_y + leg_len * np.cos(a)))
cv2.line(m, (cx, hip_y), end, 255, t)

cv2.imshow("Person", m)
cv2.waitKey(0)
cv2.destroyAllWindows()