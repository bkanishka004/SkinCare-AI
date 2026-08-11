"""
Trains the intent classifier from intents.json and saves the model to data.pth.

Run this whenever you add/edit intents or patterns:
    python train.py

The Flask app (chatbot.py) does NOT train - it just loads data.pth. This keeps
server startup fast and makes retraining an explicit, separate step.
"""
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from nltk_utils import tokenize, preprocess, bag_of_words
from model import NeuralNet

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

with open("intents.json", "r") as f:
    intents = json.load(f)

all_words = []
tags = []
xy = []

for intent in intents["intents"]:
    tag = intent["tag"]
    tags.append(tag)
    for pattern in intent["patterns"]:
        w = tokenize(pattern)
        all_words.extend(w)
        xy.append((w, tag))

all_words = sorted(set(preprocess(all_words)))
tags = sorted(set(tags))

print(f"{len(xy)} training patterns across {len(tags)} intents")
print(f"{len(all_words)} unique stemmed words in vocabulary")

X_train = []
y_train = []
for (pattern_sentence, tag) in xy:
    bag = bag_of_words(pattern_sentence, all_words)
    X_train.append(bag)
    y_train.append(tags.index(tag))

X_train = np.array(X_train)
y_train = np.array(y_train)


class ChatDataset(Dataset):
    def __init__(self):
        self.x_data = X_train
        self.y_data = y_train

    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return len(self.x_data)


# Hyperparameters
batch_size = 8
hidden_size = 16          # bumped up from 8 - more intents needs more capacity
learning_rate = 0.001
num_epochs = 1000
input_size = len(all_words)
output_size = len(tags)

dataset = ChatDataset()
train_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True, num_workers=0)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = NeuralNet(input_size, hidden_size, output_size).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

for epoch in range(num_epochs):
    model.train()
    epoch_loss = 0.0
    correct = 0
    total = 0
    for words, labels in train_loader:
        words = words.to(device)
        labels = labels.to(dtype=torch.long).to(device)

        outputs = model(words)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    if (epoch + 1) % 100 == 0:
        train_acc = correct / total
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss/len(train_loader):.4f}, Train acc: {train_acc:.2%}")

print(f"Final training accuracy: {correct/total:.2%}")
print(
    "Note: this is training accuracy (on the patterns themselves), not a real "
    "measure of generalization - it will look artificially high with small "
    "datasets. Test with phrasing that ISN'T in intents.json to judge it fairly."
)

data = {
    "model_state": model.state_dict(),
    "input_size": input_size,
    "hidden_size": hidden_size,
    "output_size": output_size,
    "all_words": all_words,
    "tags": tags,
}

FILE = "data.pth"
torch.save(data, FILE)
print(f"Training complete, file saved to {FILE}")