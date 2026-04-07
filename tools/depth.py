import numpy as np
import cv2
import torch
from mvsanywhere.utils.prompt_utils import downsample_sparsedepth

prompt0 = np.load("/mnt/sunqihao/workspace/MVSAnywhere/prompt.npy")
vis = cv2.normalize(prompt0[0], None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
cv2.imwrite("prompt0.png", vis)

prompt1 = np.load("/mnt/sunqihao/workspace/MVSAnywhere/sparse_prompt.npy")
vis = cv2.normalize(prompt1[0], None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
vis = cv2.applyColorMap(vis, cv2.COLORMAP_JET)
cv2.imwrite("prompt1.png", vis)