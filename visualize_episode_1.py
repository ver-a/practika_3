import numpy as np
import matplotlib
matplotlib.use('Agg')  # Чтобы не открывать окно, а просто сохранить картинку
import matplotlib.pyplot as plt

# Загрузка данных
data = np.load('dataset/demo/episode_0000.npz')
images = data['obs']      # (T, 84, 84, 3)
actions = data['actions'] # (T, 8): 7 суставов + гриппер
print(f"Images shape: {images.shape}, Actions shape: {actions.shape}")

steps = [0, 10, 20, 30]
fig, axes = plt.subplots(1, len(steps), figsize=(15, 5))

for i, step in enumerate(steps):
    if step < len(images):
        axes[i].imshow(images[step])
        axes[i].set_title(f"Step {step}")
        axes[i].axis('off')
        
        # Печатаем полный вектор действия
        vec = np.array2string(actions[step], precision=2, suppress_small=True)
        print(f"Step {step:>3}: action = {vec}")

# Сохраняем картинку с новым именем
plt.savefig('episode_frames_1.png')
print("✅ Картинка сохранена как: episode_frames_1.png")
