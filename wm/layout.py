"""Clip layout shared by data, model and evaluation. Raw data is 30 Hz; video and touch are used at 15 Hz.

Latent step k covers video frames 4k-3..4k (Wan VAE, causal, 4x in time); k = 0 is the current frame.
Touch token k covers the same four 15 Hz samples. k = -(HIST-1)..0 is observed history, k = 1..FUT is predicted.
The action chunk of step k is rows 8k-12..8k-1: the 8 rows spanned by the step plus 4 earlier rows,
because arm state lags the command by about 4 frames (hands about 2) in SharpaDex.
"""
import numpy as np
STRIDE, SUB, HIST, FUT, ACT = 2, 4, 4, 12, 12
N_VIDEO = SUB * FUT + 1                    # 49 frames
SPAN = STRIDE * SUB * FUT                  # last raw offset, 96
K = np.arange(-(HIST - 1), FUT + 1)        # touch / action steps
VIDEO_ROWS = np.arange(N_VIDEO) * STRIDE
TOUCH_ROWS = (K[:, None] * SUB - (SUB - 1) + np.arange(SUB)) * STRIDE          # [HIST+FUT, SUB]
ACTION_ROWS = K[:, None] * STRIDE * SUB - ACT + np.arange(ACT)                 # [HIST+FUT, ACT]
FINGERS = ("thumb", "index", "middle", "ring", "little")
# joint indices of each fingertip's finger in the 65-D vector, padded with -1 to 5
JOINTS = np.array([[o + j if j < e else -1 for j in range(b, b + 5)] for o in (7, 36) for b, e in ((0, 5), (5, 9), (9, 13), (13, 17), (17, 22))])
