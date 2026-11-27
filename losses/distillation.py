import torch.nn.functional as F


def distillation_loss(student_logits, teacher_logits, old_class_count: int, temperature: float = 2.0):
    if old_class_count < 1 or temperature <= 0:
        raise ValueError("KD needs previously known classes and positive temperature")
    if teacher_logits.shape[-1] != old_class_count or student_logits.shape[-1] < old_class_count:
        raise ValueError("Teacher output size and Student old-class prefix do not match")
    s = student_logits[:, :old_class_count] / temperature
    t = teacher_logits / temperature
    return (temperature ** 2) * F.kl_div(F.log_softmax(s, dim=-1), F.softmax(t, dim=-1), reduction="batchmean")
