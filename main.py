import torch
import torchvision
from tqdm import tqdm
from torchvision.transforms import ToTensor, Compose
from torch.utils.data import DataLoader

from Model.Base import BaseModel
from Optimizer.STDP import STDP
from Transforms.PoissonEncoder import PoissonEncoder
from Configurations.Base import BaseConfig
from Utils.Helpers import plot_weights

torch.manual_seed(42)

transforms = Compose([
    ToTensor(),
    PoissonEncoder(time_steps=BaseConfig.TIME_STEPS)
])

test_dataset = torchvision.datasets.MNIST(root='./data',
                                          train=False,
                                          download=True,
                                          transform=transforms)
train_dataset = torchvision.datasets.MNIST(root='./data',
                                           train=True,
                                           download=True,
                                           transform=transforms)


train_dataloader = DataLoader(train_dataset, batch_size=1,
                              sampler=torch.utils.data.SubsetRandomSampler(range(0,4000)))
val_dataloader = DataLoader(train_dataset, batch_size=1,
                            sampler=torch.utils.data.SubsetRandomSampler(range(4000,5000)))
test_dataloader = DataLoader(test_dataset, batch_size=1,
                             sampler=torch.utils.data.SubsetRandomSampler(range(2000)))


model = BaseModel(input_size=BaseConfig.INPUT_SIZE, output_size=BaseConfig.OUTPUT_SIZE,threshold=BaseConfig.HyperParams.MEMBRANE_POTENTIAL_THRESHOLD,target_sum_ratio=BaseConfig.HyperParams.TARGET_SUM_RATIO,refactory_step_size=BaseConfig.HyperParams.REFRACTORY_STEP_SIZE)
optim = STDP(params=[model.W], A_plus=BaseConfig.STDPConfigs.A_PLUS, A_minus=BaseConfig.STDPConfigs.A_MINUS, tau_pre=BaseConfig.STDPConfigs.TAU_PRE, tau_post=BaseConfig.STDPConfigs.TAU_POST)

label_spike_count = torch.zeros(BaseConfig.NUM_CLASSES, BaseConfig.OUTPUT_SIZE)
neuron_label_map = None

for epoch in tqdm(range(BaseConfig.EPOCHS), desc="Training Epochs"):
    label_spike_count.zero_()

    # Training
    model.train()
    for images, labels in train_dataloader:
        spike_train = images.squeeze(0)
        model.reset_model()
        post_spikes = model(spike_train)

        optim.step(spike_train, post_spikes)
        model.normalize_weights()
        label_spike_count[labels.item()] += post_spikes.sum(dim=0)

    neuron_label_map = torch.argmax(label_spike_count, dim=0)
    active_units = torch.unique(neuron_label_map).size(0)

    # Validation
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_dataloader:
            spike_train = images.squeeze(0)
            model.reset_model()
            post_spikes = model(spike_train)

            spike_counts = post_spikes.sum(dim=0)
            winner_neuron = torch.argmax(spike_counts)
            predicted_label = neuron_label_map[winner_neuron].item()

            correct += (predicted_label == labels.item())
            total += 1

    val_acc = 100.0 * correct / total if total > 0 else 0.0
    tqdm.write(f"Epoch {epoch+1}/{BaseConfig.EPOCHS}, Active Classes: {active_units}/{BaseConfig.NUM_CLASSES}, Val Acc: {val_acc:.2f}%")


neuron_label_map = torch.argmax(label_spike_count, dim=0)
print("Evaluating...")

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_dataloader:
        spike_train = images.squeeze(0)

        model.reset_model()
        post_spikes = model(spike_train)

        spike_counts = post_spikes.sum(dim=0)
        winner_neuron = torch.argmax(spike_counts)

        predicted_label = neuron_label_map[winner_neuron].item()

        correct += (predicted_label == labels.item())
        total += 1

accuracy = 100.0 * correct / total
print(f"\nTest Accuracy: {accuracy:.2f}%")

plot_weights(model,output_size=BaseConfig.OUTPUT_SIZE)