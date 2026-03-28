import torch
import torch.nn as nn

# Tensor.transpose(0, 1) 交换维度

x = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

print("x的值如下:")
print(x)

# torch.tril(x, diagonal=0) 上三角矩阵，diagonal=0表示主对角线，diagonal=1表示次对角线，diagonal=-1表示反对角线
print("torch.triu(x)的值如下")
print(torch.triu(x))
'''输出
tensor([[1, 2, 3],
        [0, 5, 6],
        [0, 0, 9]])
'''
print("torch.tril(x, diagonal=1)的值如下：")
print(torch.triu(x, diagonal=1))
'''输出
tensor([[1, 2, 0],
        [4, 5, 6],
        [7, 8, 9]])
        '''
print("torch.tril(x, diagonal=-1)的值如下：")
print(torch.triu(x, diagonal=-1))
'''输出
tensor([[1, 2, 3],
        [4, 5, 6],
        [0, 8, 9]])
'''
