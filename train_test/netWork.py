import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import os
import argparse

# 设置随机种子，保证结果可复现
def set_seed(seed=42):
    """设置随机种子，确保实验可复现"""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

# 自定义数据集类
class RegressionDataset(Dataset):
    """回归问题的自定义数据集类"""
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).view(-1, 1)  # 确保y是列向量

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# 数据处理模块
class DataProcessor:
    """数据处理类，负责数据加载、预处理和划分"""
    def __init__(self, test_size=0.2, random_state=42):
        self.test_size = test_size
        self.random_state = random_state
        self.X_scaler = StandardScaler()
        self.y_scaler = StandardScaler()  # 对于回归问题，y也可以标准化

    def load_and_preprocess(self, X, y):
        """加载并预处理数据"""
        # 对特征进行标准化
        X_scaled = self.X_scaler.fit_transform(X)
        # 对目标变量进行标准化（可选，根据具体问题决定）
        y_scaled = self.y_scaler.fit_transform(y.reshape(-1, 1)).flatten()

        # 创建数据集
        dataset = RegressionDataset(X_scaled, y_scaled)

        # 划分训练集和测试集
        test_size = int(len(dataset) * self.test_size)
        train_size = len(dataset) - test_size
        train_dataset, test_dataset = random_split(
            dataset, [train_size, test_size],
            generator=torch.Generator().manual_seed(self.random_state)
        )

        return train_dataset, test_dataset

    def inverse_transform_y(self, y_scaled):
        """将标准化后的预测值转换回原始尺度"""
        return self.y_scaler.inverse_transform(y_scaled.reshape(-1, 1)).flatten()

# 模型定义
class FullyConnectedNN(nn.Module):
    """全连接神经网络模型"""
    def __init__(self, input_dim, hidden_dims=[64, 32], dropout_rate=0.0):
        """
        初始化全连接神经网络
        input_dim: 输入特征维度
        hidden_dims: 隐藏层维度列表，每个元素表示对应隐藏层的神经元数量
        dropout_rate: dropout概率，用于防止过拟合
        """
        super(FullyConnectedNN, self).__init__()

        # 构建网络层
        layers = []
        prev_dim = input_dim

        # 添加隐藏层
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())  # 使用ReLU激活函数
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        # 添加输出层（回归问题输出维度为1）
        layers.append(nn.Linear(prev_dim, 1))

        # 组合所有层
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        """前向传播"""
        return self.model(x)

# 自定义损失函数
class CustomLoss(nn.Module):
    """自定义损失函数，可以灵活添加各种损失项"""
    def __init__(self, mse_weight=1.0, custom_term_weight=0.0):
        """
        初始化自定义损失函数
        mse_weight: MSE损失项的权重
        custom_term_weight: 自定义损失项的权重
        """
        super(CustomLoss, self).__init__()
        self.mse_weight = mse_weight
        self.custom_term_weight = custom_term_weight
        self.mse_loss = nn.MSELoss()

    def forward(self, predictions, targets):
        """
        计算损失
        predictions: 模型预测值
        targets: 真实目标值
        """
        # 基础MSE损失
        mse_loss = self.mse_loss(predictions, targets)

        # 自定义损失项示例（可以根据需要修改）
        # 这里示例：添加一个简单的正则化项，惩罚过大的预测值
        custom_loss = torch.mean(torch.square(predictions)) if self.custom_term_weight > 0 else 0

        # 总损失 = MSE损失 + 自定义损失项
        total_loss = self.mse_weight * mse_loss + self.custom_term_weight * custom_loss

        return total_loss

# 模型训练和评估
class ModelTrainer:
    """模型训练和评估类"""
    def __init__(self, model, criterion, optimizer, device='cpu'):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.device = device
        self.best_test_r2 = -float('inf')  # 用于保存最佳模型

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            # 清零梯度
            self.optimizer.zero_grad()

            # 前向传播
            outputs = self.model(inputs)
            loss = self.criterion(outputs, targets)

            # 反向传播和优化
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * inputs.size(0)

        # 计算平均损失
        avg_loss = total_loss / len(train_loader.dataset)
        return avg_loss

    def evaluate(self, data_loader):
        """评估模型"""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []

        with torch.no_grad():  # 不需要计算梯度
            for inputs, targets in data_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                # 前向传播
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)

                total_loss += loss.item() * inputs.size(0)

                # 保存预测值和目标值用于计算R2
                all_predictions.extend(outputs.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        # 计算平均损失
        avg_loss = total_loss / len(data_loader.dataset)

        # 计算R2分数
        r2 = r2_score(all_targets, all_predictions)

        return avg_loss, r2, np.array(all_predictions), np.array(all_targets)

    def train(self, train_loader, test_loader, epochs=100, patience=10, save_path='best_model.pth'):
        """
        完整训练过程
        train_loader: 训练数据加载器
        test_loader: 测试数据加载器
        epochs: 最大训练轮数
        patience: 早停的耐心值，即多少轮没有改进就停止
        save_path: 最佳模型保存路径
        """
        # 初始化早停相关变量
        no_improve_epochs = 0

        for epoch in range(epochs):
            # 训练
            train_loss = self.train_epoch(train_loader)

            # 评估
            test_loss, test_r2, _, _ = self.evaluate(test_loader)

            # 打印本轮结果
            if (epoch + 1) % 10 == 0:  # 每10轮打印一次
                print(f'Epoch [{epoch+1}/{epochs}], '
                      f'Train Loss: {train_loss:.6f}, '
                      f'Test Loss: {test_loss:.6f}, '
                      f'Test R2: {test_r2:.6f}')

            # 检查是否是最佳模型
            if test_r2 > self.best_test_r2:
                self.best_test_r2 = test_r2
                self.save_model(save_path)
                no_improve_epochs = 0  # 重置计数器
            else:
                no_improve_epochs += 1
                # 早停检查
                if no_improve_epochs >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        # 加载最佳模型
        self.load_model(save_path)

        # 最终评估
        train_loss, train_r2, _, _ = self.evaluate(train_loader)
        test_loss, test_r2, _, _ = self.evaluate(test_loader)

        print("\nFinal Evaluation:")
        print(f"Train Loss: {train_loss:.6f}, Train R2: {train_r2:.6f}")
        print(f"Test Loss: {test_loss:.6f}, Test R2: {test_r2:.6f}")

        return train_loss, train_r2, test_loss, test_r2

    def save_model(self, path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        # print(f"Model saved to {path}")

    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        # print(f"Model loaded from {path}")

# 主函数，整合所有模块
def main(args):
    # 设置随机种子
    set_seed(args.seed)

    # 1. 准备示例数据（实际使用时替换为你的数据）
    # 这里生成一些随机数据作为示例，特征维度为5，样本数为100（少量数据）
    np.random.seed(args.seed)
    X = np.random.randn(args.sample_size, args.input_dim)  # 特征
    # 生成目标变量，这里用一个简单的函数关系生成
    y = 3 * X[:, 0] + 2 * X[:, 1] - 1.5 * X[:, 2] + np.random.randn(args.sample_size) * 0.5  # 目标变量

    # 2. 数据处理
    data_processor = DataProcessor(test_size=args.test_size, random_state=args.seed)
    train_dataset, test_dataset = data_processor.load_and_preprocess(X, y)

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # 3. 模型初始化
    model = FullyConnectedNN(
        input_dim=args.input_dim,
        hidden_dims=args.hidden_dims,
        dropout_rate=args.dropout_rate
    )

    # 4. 损失函数和优化器
    # 可以调整损失函数的权重，或修改CustomLoss类添加新的损失项
    criterion = CustomLoss(
        mse_weight=1.0,
        custom_term_weight=args.custom_loss_weight  # 自定义损失项权重
    )

    # 优化器，可选择不同的优化器和学习率
    if args.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"不支持的优化器: {args.optimizer}")

    # 5. 训练模型
    device = 'cuda' if torch.cuda.is_available() and args.use_cuda else 'cpu'
    print(f"使用设备: {device}")

    trainer = ModelTrainer(model, criterion, optimizer, device)

    # 开始训练
    print("开始训练...")
    train_loss, train_r2, test_loss, test_r2 = trainer.train(
        train_loader,
        test_loader,
        epochs=args.epochs,
        patience=args.patience,
        save_path=args.model_save_path
    )

    # 6. 输出最终评估指标
    print("\n最终评估指标:")
    print(f"训练集 MSE: {train_loss:.6f}, 训练集 R2: {train_r2:.6f}")
    print(f"测试集 MSE: {test_loss:.6f}, 测试集 R2: {test_r2:.6f}")

if __name__ == "__main__":
    # 解析命令行参数，方便参数调优
    parser = argparse.ArgumentParser(description='全连接神经网络用于回归预测')

    # 数据参数
    parser.add_argument('--sample_size', type=int, default=100, help='样本数量')
    parser.add_argument('--input_dim', type=int, default=5, help='输入特征维度')
    parser.add_argument('--test_size', type=float, default=0.2, help='测试集比例')

    # 模型参数
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[32, 16],
                        help='隐藏层维度，例如 --hidden_dims 64 32')
    parser.add_argument('--dropout_rate', type=float, default=0.0, help='dropout率')

    # 训练参数
    parser.add_argument('--batch_size', type=int, default=16, help='批次大小')
    parser.add_argument('--epochs', type=int, default=200, help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='权重衰减（L2正则化）')
    parser.add_argument('--optimizer', type=str, default='adam', choices=['adam', 'sgd'], help='优化器')
    parser.add_argument('--patience', type=int, default=15, help='早停耐心值')

    # 损失函数参数
    parser.add_argument('--custom_loss_weight', type=float, default=0.0,
                        help='自定义损失项的权重，0表示不使用')

    # 其他参数
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--use_cuda', action='store_true', help='是否使用GPU')
    parser.add_argument('--model_save_path', type=str, default='best_model.pth', help='模型保存路径')

    args = parser.parse_args()

    # 运行主函数
    main(args)
