import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import os
from models.pinn import PINNMultiClass
from utils import build_Ybus, physics_loss_fn


class FaultDataset(Dataset):
    def __init__(self, data_path):
        df = pd.read_csv(data_path)
        self.fault_type_map = {
            'Normal': 0, '3LG': 1, 'LG': 2, 'LLG': 3, 'LL': 4
        }

        # ── Grouped column order: all vm, then all p, then all q
        # This must match web_final.py's upload logic exactly
        vm_cols = [f'vm_{i}' for i in range(39)]
        p_cols  = [f'p_{i}'  for i in range(39)]
        q_cols  = [f'q_{i}'  for i in range(39)]
        feature_cols = vm_cols + p_cols + q_cols   # length = 117

        self.X = df[feature_cols].values.astype(np.float32)
        self.y = df['fault_type'].map(self.fault_type_map).values.astype(np.int64)

        print(f"数据加载完成: {len(self.X)} 个样本")
        print(f"故障类型分布: {np.bincount(self.y)}")

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])


def load_ybus(physics_path='final_data/ieee39_physics.npz'):
    """Load Ybus matrix and convert to PyTorch complex tensor."""
    phys_data = np.load(physics_path)
    Ybus_np = build_Ybus(39, phys_data['IEEE39_BRANCH'])
    # Convert once here — reuse every batch
    Ybus_tensor = torch.tensor(Ybus_np, dtype=torch.complex64)
    return Ybus_tensor


def train():
    print("=" * 60)
    print("开始训练 PINN 故障诊断模型")
    print("参数: hidden=128, depth=3, lambda_physics=0.1")
    print("=" * 60)

    os.makedirs('outputs/checkpoints', exist_ok=True)

    # ── Data
    dataset    = FaultDataset('final_data/ieee39_final_dataset.csv')
    dataloader = DataLoader(dataset, batch_size=256, shuffle=True)

    # ── Physics: load Ybus once before training loop
    Ybus_tensor = load_ybus('final_data/ieee39_physics.npz')
    lambda_physics = 0.1
    lambda_cls     = 1.0

    # ── Model
    model     = PINNMultiClass(in_dim=117, n_bus=39, n_classes=5,
                               hidden=128, depth=3)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=5e-4,
                           weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, verbose=True
    )

    n_epochs   = 100
    patience   = 10          # early stopping
    best_acc   = 0.0
    wait       = 0

    for epoch in range(n_epochs):
        model.train()
        total_cls_loss  = 0.0
        total_phys_loss = 0.0
        correct = 0
        total   = 0

        for X, y in dataloader:
            optimizer.zero_grad()

            # ── Forward pass
            logits, Vm_hat, Va_hat = model(X)

            # ── Classification loss
            cls_loss = criterion(logits, y)

            # ── Physics loss
            # Features layout: vm(0:39) | p(39:78) | q(78:117)
            P_meas = X[:, 39:78].float()
            Q_meas = X[:, 78:117].float()

            phys_loss = physics_loss_fn(
                Vm_hat, Va_hat,
                P_meas, Q_meas,
                Ybus_tensor,
                lambda_physics=lambda_physics
            )

            # ── Combined loss  (THE KEY LINE that was missing before)
            loss = lambda_cls * cls_loss + phys_loss

            loss.backward()

            # Gradient clipping prevents exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            total_cls_loss  += cls_loss.item()
            total_phys_loss += phys_loss.item()
            preds    = torch.argmax(logits, dim=1)
            correct += (preds == y).sum().item()
            total   += len(y)

        acc          = correct / total
        avg_cls_loss = total_cls_loss  / len(dataloader)
        avg_phy_loss = total_phys_loss / len(dataloader)

        scheduler.step(avg_cls_loss)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1:3d}/{n_epochs} | "
                  f"ClsLoss: {avg_cls_loss:.4f} | "
                  f"PhysLoss: {avg_phy_loss:.4f} | "
                  f"Acc: {acc:.4f}")

        # ── Save best model
        if acc > best_acc:
            best_acc = acc
            wait = 0
            torch.save(model.state_dict(),
                       'outputs/checkpoints/best_model.pth')
            print(f"  ✓ 保存最佳模型 (准确率: {best_acc:.4f})")
        else:
            wait += 1
            if wait >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print("=" * 60)
    print(f"训练完成！最佳准确率: {best_acc:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    train()