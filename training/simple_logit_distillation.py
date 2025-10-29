"""A minimal example of logit-based knowledge distillation.

This script trains a "teacher" network on a toy classification dataset and
then distils its knowledge into a smaller "student" network by directly
matching their logits.  The goal is to provide the smallest, clearest example
of distillation without additional infrastructure or dependencies.
"""
# 引入未来特性 annotations，使类型注解在运行时不会立即求值
from __future__ import annotations

# 导入命令行参数解析模块
import argparse
# 导入数据类装饰器，用于定义配置对象
from dataclasses import dataclass
# 导入类型提示工具 Iterable 和 Tuple
from typing import Iterable, Tuple

# 导入 PyTorch 主包
import torch
# 从 torch.nn 导入神经网络相关模块
from torch import nn
# 从 torch.utils.data 导入数据加载器和数据集基类
from torch.utils.data import DataLoader, Dataset


@dataclass
class DistillationConfig:
    """Configuration options for the distillation run."""

    # mini-batch 的大小
    batch_size: int = 64
    # 教师模型训练的轮数
    teacher_epochs: int = 30
    # 学生模型蒸馏训练的轮数
    student_epochs: int = 50
    # 优化器学习率
    learning_rate: float = 1e-2
    # 蒸馏温度，用于平滑 logits
    temperature: float = 1.0
    # 训练所用设备，优先使用 GPU
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class ToyClassificationDataset(Dataset[Tuple[torch.Tensor, torch.Tensor]]):
    """Linearly separable toy dataset used for the demo."""

    def __init__(self, *, num_samples: int = 1_024, features: int = 20, classes: int = 4, seed: int = 0) -> None:
        # 使用固定随机种子构造生成器以保证可复现
        generator = torch.Generator().manual_seed(seed)
        # 随机生成线性分类器的权重矩阵 (features x classes)
        weights = torch.randn(features, classes, generator=generator)
        # 随机生成特征矩阵 (num_samples x features)
        features_tensor = torch.randn(num_samples, features, generator=generator)
        # 通过矩阵乘法得到每个样本的 logits
        logits = features_tensor @ weights
        # 取最大 logit 的索引作为标签
        labels = logits.argmax(dim=-1)

        # 缓存生成好的特征张量
        self._features = features_tensor
        # 缓存对应的标签张量
        self._labels = labels

    def __len__(self) -> int:  # noqa: D401 - short alias
        """Return dataset size."""

        # 返回样本数量
        return self._labels.numel()

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:  # noqa: D401 - short alias
        """Return a single `(feature, label)` pair."""

        # 返回指定索引的 (特征, 标签) 二元组
        return self._features[idx], self._labels[idx]


class FeedForwardNet(nn.Module):
    """Simple fully-connected network used for both teacher and student."""

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        # 调用父类构造函数初始化 nn.Module
        super().__init__()
        # 使用 nn.Sequential 构建一个简单的前馈网络
        self.net = nn.Sequential(
            # 第一层线性层，将输入映射到隐藏层
            nn.Linear(input_dim, hidden_dim),
            # 使用 ReLU 激活函数引入非线性
            nn.ReLU(),
            # 第二层线性层，将隐藏层输出映射到类别数
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # noqa: D401 - simple wrapper
        """Return class logits."""

        # 前向传播，输出每个类别的 logits
        return self.net(inputs)


def train_epoch(
    model: nn.Module,
    dataloader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    criterion: nn.Module,
    optimiser: torch.optim.Optimizer,
    *,
    device: str,
) -> float:
    """Standard supervised training loop for a single epoch."""

    # 将模型切换到训练模式，启用梯度和正则化
    model.train()
    # 累积损失，用于计算平均损失
    total_loss = 0.0
    # 遍历一个 epoch 内的所有 mini-batch
    for features, labels in dataloader:
        # 将特征和标签移动到目标设备上
        features, labels = features.to(device), labels.to(device)
        # 在每个 batch 前清空梯度
        optimiser.zero_grad()
        # 模型前向计算 logits
        logits = model(features)
        # 计算交叉熵损失
        loss = criterion(logits, labels)
        # 反向传播计算梯度
        loss.backward()
        # 根据梯度更新参数
        optimiser.step()
        # 将当前 batch 的损失乘样本数累加
        total_loss += loss.item() * features.size(0)
    # 返回平均损失值
    return total_loss / len(dataloader.dataset)


def evaluate(
    model: nn.Module,
    dataloader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    *,
    device: str,
) -> float:
    """Compute accuracy of a model on the provided dataset."""

    # 切换到评估模式，关闭 Dropout 等训练特性
    model.eval()
    # 记录预测正确的样本数
    correct = 0
    # 在评估时不需要梯度，节省显存和计算
    with torch.no_grad():
        # 遍历所有 batch，统计预测正确的数量
        for features, labels in dataloader:
            # 将数据移动到目标设备
            features, labels = features.to(device), labels.to(device)
            # 计算 logits 并取概率最大的类别索引作为预测
            predictions = model(features).argmax(dim=-1)
            # 比较预测和真实标签，累加正确数量
            correct += (predictions == labels).sum().item()
    # 返回准确率（正确数 / 总样本数）
    return correct / len(dataloader.dataset)


def logit_matching_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float,
) -> torch.Tensor:
    """Match student and teacher logits via mean-squared-error."""

    # 对学生 logits 进行温度缩放，控制平滑程度
    scaled_student = student_logits / temperature
    # 对教师 logits 进行同样的温度缩放，同时使用 detach 阻断梯度
    scaled_teacher = teacher_logits.detach() / temperature
    # 使用均方误差度量学生和教师 logits 之间的差异
    return torch.mean((scaled_student - scaled_teacher) ** 2)


def distil_epoch(
    student: nn.Module,
    teacher: nn.Module,
    dataloader: Iterable[Tuple[torch.Tensor, torch.Tensor]],
    optimiser: torch.optim.Optimizer,
    *,
    device: str,
    temperature: float,
) -> float:
    """Run one distillation epoch by matching logits."""

    # 学生模型设为训练模式
    student.train()
    # 教师模型固定在评估模式，避免其参数更新
    teacher.eval()
    # 初始化蒸馏损失累积值
    total_loss = 0.0
    # 遍历每个 batch，使用教师输出引导学生
    for features, _ in dataloader:
        # 将输入数据移动到目标设备
        features = features.to(device)
        # 清空优化器梯度
        optimiser.zero_grad()
        # 教师前向推理，关闭梯度计算
        with torch.no_grad():
            teacher_logits = teacher(features)
        # 学生前向推理得到自身 logits
        student_logits = student(features)
        # 计算学生与教师 logits 的蒸馏损失
        loss = logit_matching_loss(student_logits, teacher_logits, temperature=temperature)
        # 反向传播更新学生网络
        loss.backward()
        optimiser.step()
        # 累计加权后的损失总和
        total_loss += loss.item() * features.size(0)
    # 返回平均蒸馏损失
    return total_loss / len(dataloader.dataset)


def run_demo(config: DistillationConfig) -> None:
    # 构造一个玩具数据集实例
    dataset = ToyClassificationDataset()
    # 创建数据加载器，实现按 batch 抽样与打乱
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)

    # 读取输入维度信息（特征数）
    input_dim = dataset._features.shape[1]
    # 读取标签中包含的类别数量
    num_classes = dataset._labels.unique().numel()

    # 创建教师模型，隐藏层较宽以获得较强表达能力
    teacher = FeedForwardNet(input_dim, hidden_dim=64, num_classes=num_classes).to(config.device)
    # 创建学生模型，隐藏层更窄以模拟轻量化模型
    student = FeedForwardNet(input_dim, hidden_dim=16, num_classes=num_classes).to(config.device)

    # 为教师模型构造 Adam 优化器
    teacher_optim = torch.optim.Adam(teacher.parameters(), lr=config.learning_rate)
    # 为学生模型构造 Adam 优化器
    student_optim = torch.optim.Adam(student.parameters(), lr=config.learning_rate)

    # 定义教师训练阶段使用的交叉熵损失函数
    criterion = nn.CrossEntropyLoss()

    # 打印提示信息，开始教师模型训练
    print("Training teacher...")
    # 按配置循环训练指定轮数
    for epoch in range(1, config.teacher_epochs + 1):
        # 调用标准训练函数返回当轮平均损失
        loss = train_epoch(teacher, dataloader, criterion, teacher_optim, device=config.device)
        # 评估教师模型在训练集上的准确率
        acc = evaluate(teacher, dataloader, device=config.device)
        # 打印当前轮次的损失和准确率
        print(f"Teacher epoch {epoch:02d}: loss={loss:.4f}, accuracy={acc:.3f}")

    # 打印提示信息，开始对学生模型进行蒸馏
    print("\nDistilling student via logit matching...")
    # 循环执行学生训练若干轮
    for epoch in range(1, config.student_epochs + 1):
        # 运行一轮蒸馏训练，返回平均蒸馏损失
        loss = distil_epoch(
            student,
            teacher,
            dataloader,
            student_optim,
            device=config.device,
            temperature=config.temperature,
        )
        # 评估学生模型当前准确率
        acc = evaluate(student, dataloader, device=config.device)
        # 打印当前轮次的蒸馏损失和准确率
        print(f"Student epoch {epoch:02d}: distill_loss={loss:.4f}, accuracy={acc:.3f}")


def parse_args() -> DistillationConfig:
    # 创建一个命令行参数解析器，并设置脚本说明
    parser = argparse.ArgumentParser(description="Minimal logit-based knowledge distillation demo")
    # 添加 batch_size 参数，允许覆盖默认配置
    parser.add_argument("--batch_size", type=int, default=DistillationConfig.batch_size)
    # 添加教师训练轮数参数
    parser.add_argument("--teacher_epochs", type=int, default=DistillationConfig.teacher_epochs)
    # 添加学生训练轮数参数
    parser.add_argument("--student_epochs", type=int, default=DistillationConfig.student_epochs)
    # 添加学习率参数
    parser.add_argument("--learning_rate", type=float, default=DistillationConfig.learning_rate)
    # 添加蒸馏温度参数
    parser.add_argument("--temperature", type=float, default=DistillationConfig.temperature)
    # 添加设备参数，允许用户手动指定 CPU 或 GPU
    parser.add_argument("--device", type=str, default=DistillationConfig.device)
    # 解析命令行输入得到命名空间对象
    args = parser.parse_args()
    # 将解析结果封装成 DistillationConfig 实例返回
    return DistillationConfig(
        batch_size=args.batch_size,
        teacher_epochs=args.teacher_epochs,
        student_epochs=args.student_epochs,
        learning_rate=args.learning_rate,
        temperature=args.temperature,
        device=args.device,
    )


if __name__ == "__main__":
    # 解析命令行参数并得到配置对象
    configuration = parse_args()
    # 根据配置运行完整的示例流程
    run_demo(configuration)
