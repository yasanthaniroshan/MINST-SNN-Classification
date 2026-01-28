from matplotlib import pyplot as plt
from Configurations.Base import BASE_PATH
import os

ASSET_PATH:os.PathLike = os.path.join(BASE_PATH,"assets")

def plot_weights(model,output_size=10):
    weights = model.W.data.cpu().numpy()
    number_of_rows = output_size // 5 + (1 if output_size % 5 != 0 else 0)
    number_of_cols = min(output_size, 5)
    fig, axes = plt.subplots(number_of_rows, number_of_cols, figsize=(10, 5))
    for i in range(output_size):
        ax = axes[i//5, i%5]
        # Reshape to 28x28 for MNIST
        img = weights[:, i].reshape(28, 28)
        ax.imshow(img, cmap="hot")
        ax.set_title(f"Neuron {i}")
        ax.axis("off")
    plt.tight_layout()
    if not os.path.exists(ASSET_PATH):
        os.makedirs(ASSET_PATH)
    plt.savefig(os.path.join(ASSET_PATH, "weight_visualization.png"))
    # plt.show()