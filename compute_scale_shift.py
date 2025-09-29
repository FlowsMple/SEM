import os
import h5py
import numpy as np
def compute_scale_shift(state_min, state_max):
    state_min = np.asarray(state_min)
    state_max = np.asarray(state_max)

    eps = 1e-8
    range_val = state_max - state_min
    range_val = np.where(range_val < eps, eps, range_val)
    
    scale = 2.0 / range_val
    shift = -(state_max + state_min) / range_val 
    
    return scale, shift

def compute(root_dir, file_extension=".hdf5"):
    global_min = None
    global_max = None

    file_paths = [
        os.path.join(root_dir, f)
        for f in os.listdir(root_dir)
        if f.endswith(file_extension)
    ]

    if not file_paths:
        raise ValueError(f"No {file_extension} files found in {root_dir}")
    state_max = None
    state_min = None
    for file_path in file_paths:
        with h5py.File(file_path, "r") as f:
            joint_positions = f["joint_action"]["vector"][:]
            if state_max is None:
                state_max = np.max(joint_positions, axis=0)
                state_min = np.min(joint_positions, axis=0)
            else:
                state_max = np.maximum(state_max, np.max(joint_positions, axis=0))
                state_min = np.minimum(state_min, np.min(joint_positions, axis=0))
    scale, shift = compute_scale_shift(state_min, state_max)
    scale_shift_list = np.stack([scale, shift], axis=1).tolist()
    print(scale_shift_list)
    
if __name__ == "__main__":
    compute("/mnt/data/zijian/RoboTwin/data/place_shoe/demo_clean_eval_ori/data")