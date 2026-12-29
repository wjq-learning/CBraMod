try:
	import torch

	if not torch.cuda.is_available():
		print("CUDA is not available.")
	else:
		device = torch.device("cuda")
		result = torch.tensor([1.0, 2.0], device=device).sum()
		torch.cuda.synchronize()
		print(f"CUDA is working: {torch.cuda.get_device_name(device)} (test result: {result.item()})")
except ImportError:
	print("PyTorch is not installed; install it to check CUDA.")
except Exception as error:
	print(f"CUDA test failed: {error}")
