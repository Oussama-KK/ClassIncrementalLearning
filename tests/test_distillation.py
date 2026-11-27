import torch
from torch import nn
from losses.distillation import distillation_loss
from methods.rehearsal_kd import make_teacher


def test_distillation_old_logits_only_and_gradients():
    student=torch.tensor([[1.0,2.0,9.0,8.0]],requires_grad=True)
    teacher=torch.tensor([[2.0,1.0]])
    loss=distillation_loss(student,teacher,2,2)
    loss.backward()
    assert student.grad[0,:2].abs().sum()>0
    assert student.grad[0,2:].abs().sum()==0


def test_teacher_is_frozen():
    net=nn.Sequential(nn.Linear(4,8),nn.ReLU(),nn.Linear(8,2))
    teacher=make_teacher(net)
    assert all(not p.requires_grad for p in teacher.parameters())
    assert all(p.requires_grad for p in net.parameters())
