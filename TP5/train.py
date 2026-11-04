import torch
import torch.nn as nn
from torchvision import models
from torch.utils.tensorboard import SummaryWriter

from model import ImageCaptioningModel
from dataset import train_loader, test_loader
from text_utils import (
    tokenize, untokenize,
    word2idx, idx2word,
    pretrained_embeddings
)

# --- Initialisation ---

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device :", device)

cnn_model = models.resnet50(
    weights=models.ResNet50_Weights.DEFAULT
)

# Gel des poids de ResNet
for param in cnn_model.parameters():
    param.requires_grad = False

# Gel des embeddings Word2Vec (emb_layer.requires_grad dans text_utils ne gèle pas les poids)
pretrained_embeddings.weight.requires_grad = False

model = ImageCaptioningModel(
    cnn_model,
    pretrained_embeddings,
    lstm_hidden_dim=512
).to(device)

# --- Hyperparamètres ---

lr = 0.001
num_epochs = 15

optimizer = torch.optim.Adam(model.parameters(), lr=lr)

criterion = nn.CrossEntropyLoss(ignore_index=0)

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer, step_size=5, gamma=0.1
)

writer = SummaryWriter("runs/captioning")

print("Debut de l'entrainement")

# --- Entraînement ---

for epoch in range(num_epochs):
    model.train()
    model.cnn.eval()
    total_loss = 0

    for i, (images, captions) in enumerate(train_loader):

        optimizer.zero_grad(set_to_none=True)

        images = images.to(device)

        caps = torch.LongTensor(
            [tokenize(x, word2idx) for x in captions[0]]
        ).to(device)

        outputs = model(images, caps[:, :-1])

        loss = criterion(
            outputs.reshape(-1, outputs.shape[-1]),
            caps[:, 1:].reshape(-1)
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (i + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{num_epochs} | Batch {i + 1}/{len(train_loader)} | Loss : {total_loss / 10:.4f}")
            writer.add_scalar(
                'Loss/Train_Step',
                total_loss / 10,
                epoch * len(train_loader) + i
            )
            total_loss = 0

    # --- Évaluation ---

    model.eval()
    val_loss = 0

    with torch.no_grad():
        for images, captions in test_loader:

            images = images.to(device)

            caps = torch.LongTensor(
                [tokenize(x, word2idx) for x in captions[0]]
            ).to(device)

            outputs = model(images, caps[:, :-1])

            loss = criterion(
                outputs.reshape(-1, outputs.shape[-1]),
                caps[:, 1:].reshape(-1)
            )

            val_loss += loss.item()

            # Visualisation d'une prédiction
            predictions = outputs[-1].argmax(dim=-1)

            pred_text = " ".join(
                untokenize(predictions.cpu().numpy(), idx2word)
            )

            true_text = " ".join(
                untokenize(caps[-1][1:].cpu().numpy(), idx2word)
            )

    print(f"Epoch {epoch + 1}")
    print(f"Validation loss : {val_loss / len(test_loader):.4f}")
    print(f"Prediction : {pred_text}")
    print(f"Target     : {true_text}")

    writer.add_scalar(
        'Loss/Validation',
        val_loss / len(test_loader),
        epoch
    )

    scheduler.step()

    writer.add_scalar(
        'LR',
        scheduler.get_last_lr()[0],
        epoch
    )

writer.close()