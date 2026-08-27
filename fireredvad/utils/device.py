import torch


def get_device(use_gpu: bool) -> torch.device:
	if not use_gpu:
		return torch.device("cpu")
	if torch.cuda.is_available():
		return torch.device("cuda")
	if torch.xpu.is_available():
		return torch.device("xpu")
	return torch.device("cpu")
