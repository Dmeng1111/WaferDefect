import numpy as np
import torch
from baseline import CNN
import matplotlib.pyplot as plt

data = np.load('Wafer_Map_Datasets.npz')
X, y = data['arr_0'], data['arr_1']
X = (X/2.0).astype(np.float32)[:,None,:,:]

device = torch.device('cuda')
model = CNN().to(device)
model.load_state_dict(torch.load('best_model.pth', map_location=device))

idx = np.random.randint(0, len(X))
img, label = X[idx], y[idx]
pred = model(torch.from_numpy(img[None]).to(device)).cpu().detach().numpy()[0]

plt.figure(figsize=(3,3))
plt.imshow(img[0], cmap='gray')
plt.title(f'True: {label}\nPred: {pred.round(2)}')
plt.axis('off')
plt.savefig('demo.png', dpi=150)
print('demo.png saved')