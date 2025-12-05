import torch

x = torch.rand(5000, 5000).cuda()
y = torch.rand(5000, 5000).cuda()

z = torch.matmul(x, y)

print("Computation done on:", z.device)
