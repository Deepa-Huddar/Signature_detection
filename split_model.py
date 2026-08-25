import torch
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "model/weights_ssd_vgg16_model.pth"
print(MODEL_PATH)
# 1. Load the original .pth file
full_state_dict = torch.load(MODEL_PATH)

# Get all keys (layer names)
keys = list(full_state_dict.keys())
third = len(keys) // 3

# 2. Split the keys into 3 parts
part1_keys = keys[:third]
part2_keys = keys[third : 2 * third]
part3_keys = keys[2 * third :]

# Create new state dicts for each part
state_dict_1 = {k: full_state_dict[k] for k in part1_keys}
state_dict_2 = {k: full_state_dict[k] for k in part2_keys}
state_dict_3 = {k: full_state_dict[k] for k in part3_keys}

# 3. Save into 3 separate files
torch.save(state_dict_1, MODEL_PATH.parent / "model_part1.pth")
torch.save(state_dict_2, MODEL_PATH.parent / "model_part2.pth")
torch.save(state_dict_3, MODEL_PATH.parent / "model_part3.pth")