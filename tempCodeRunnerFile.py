cv2.fillPoly(
    m_down, [np.array(down_pts, dtype=np.int32).reshape((-1, 1, 2))], color=255
)