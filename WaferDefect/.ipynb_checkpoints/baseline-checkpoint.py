# baseline_torch.py
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from tqdm import tqdm   # 进度条

# 1. 读数据
data = np.load('Wafer_Map_Datasets.npz')
X, y = data['arr_0'], data['arr_1'].astype(np.float32)

# 2. 归一化 & reshape → (N,1,52,52)
X = (X / 2.0).astype(np.float32)[:, None, :, :]

# 3. 划分训练/验证
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y.sum(axis=1))

# 4. 转 Tensor + DataLoader
X_train = torch.from_numpy(X_train)
X_val   = torch.from_numpy(X_val)
y_train = torch.from_numpy(y_train)
y_val   = torch.from_numpy(y_val)

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=256, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_val,   y_val),   batch_size=256)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

# 5. 轻量 CNN
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 8)
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x))

model = CNN().to(device)

# 6. 损失 & 优化器
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# 7. 训练 + 验证
epochs = 12
for epoch in range(1, epochs + 1):
    # ---- 训练 ----
    model.train()
    train_loss = 0.0
    for xb, yb in tqdm(train_loader, desc=f'Epoch {epoch:02d}/Train'):
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * xb.size(0)
    train_loss /= len(train_loader.dataset)

    # ---- 验证 ----
    model.eval()
    val_loss, y_true_all, y_pred_all = 0.0, [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            preds = model(xb)
            val_loss += criterion(preds, yb).item() * xb.size(0)
            y_true_all.append(yb.cpu())
            y_pred_all.append(preds.cpu())
    val_loss /= len(val_loader.dataset)
    y_true_all = torch.cat(y_true_all).numpy()
    y_pred_all = torch.cat(y_pred_all).numpy()

    # 避开单一类别标签，计算 micro AUC
    try:
        val_auc = roc_auc_score(y_true_all, y_pred_all, average='micro')
    except ValueError:
        val_auc = float('nan')

    print(f'Epoch {epoch:02d} | '
          f'Train Loss: {train_loss:.4f} | '
          f'Val Loss: {val_loss:.4f} | '
          f'Val AUC: {val_auc:.4f}')
# 在 baseline_torch.py 末尾加两行
torch.save(model.state_dict(), 'best_model.pth')
print('Model saved → best_model.pth')