import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import random
import ssl
import certifi
import numpy as np
from sklearn.svm import OneClassSVM
from sklearn.metrics import classification_report, confusion_matrix

ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())

# Vérifier si un GPU est disponible
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Utilisation de l'appareil : {device}")

# Préparer les transformations et charger les données MNIST
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])

# Télécharger les données
dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
testset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# Diviser le jeu d'entraînement en jeu d'entraînement et de validation

trainset, valset = random_split(dataset, [50000, 10000])
trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
valloader = DataLoader(valset, batch_size=64, shuffle=True)
testloader = DataLoader(testset, batch_size=64, shuffle=True)


# Afficher 10 images aléatoires du dataset avec leurs étiquettes
def show_random_images(dataset, num_images=10):
    fig, axes = plt.subplots(1, num_images, figsize=(15, 2))
    indices = random.sample(range(len(dataset)), num_images)

    for i, idx in enumerate(indices):
        image, label = dataset[idx]
        axes[i].imshow(image.squeeze(), cmap='gray')
        axes[i].set_title(f'Label: {label}')
        axes[i].axis('off')

    plt.show()

# Appel de la fonction pour afficher les images
print("Affichage de 10 images aléatoires du dataset :")
show_random_images(dataset)



# 1. Définir les modèles MLP, CNN et Transformer
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)
        x = x.view(-1, 64 * 7 * 7)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class FixedPositionalEncoding(nn.Module):
    def __init__(self, embed_dim, seq_len=196):
        super(FixedPositionalEncoding, self).__init__()
        self.encoding = torch.zeros(seq_len, embed_dim)
        position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_dim, 2).float() * (-torch.log(torch.tensor(10000.0)) / embed_dim))
        self.encoding[:, 0::2] = torch.sin(position * div_term)
        self.encoding[:, 1::2] = torch.cos(position * div_term)
        self.encoding = self.encoding.unsqueeze(1)  # Ajouter une dimension batch (1, seq_len, embed_dim)

    def forward(self, x):
        # Ajout de l'encodage positionnel
        seq_len, batch_size, embed_dim = x.size()
        return x + self.encoding[:seq_len, :].to(x.device)

class TransformerModel(nn.Module):
    def __init__(self):
        super(TransformerModel, self).__init__()
        self.embedding = nn.Linear(4, 32)  # Pour des patches de 2x2 (4 pixels)
        self.positional_encoding = FixedPositionalEncoding(embed_dim=32, seq_len=196)
        encoder_layer = nn.TransformerEncoderLayer(d_model=32, nhead=4, batch_first=False)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(32, 10)
    
    def forward(self, x):
        # x shape: (batch_size, 1, 28, 28)
        # Diviser en patches de 2x2: (batch_size, 196, 4)
        batch_size = x.size(0)
        x = x.view(batch_size, 1, 28, 28)
        # Reshape pour créer des patches de 2x2
        patches = x.unfold(2, 2, 2).unfold(3, 2, 2)  # (batch_size, 1, 14, 14, 2, 2)
        patches = patches.contiguous().view(batch_size, 14, 14, 4)  # (batch_size, 14, 14, 4)
        patches = patches.view(batch_size, 196, 4)  # (batch_size, 196, 4)
        
        # Embedding: (batch_size, 196, 32)
        x = self.embedding(patches)  # (batch_size, 196, 32)
        x = x.permute(1, 0, 2)  # (196, batch_size, 32) pour TransformerEncoder
        x = self.positional_encoding(x)
        x = self.transformer(x)  # (196, batch_size, 32)
        x = x.mean(dim=0)  # Pooling global: (batch_size, 32)
        x = self.fc(x)  # (batch_size, 10)
        return x

# Initialiser les modèles, la fonction de perte et les optimiseur
mlp_model = SimpleNN()
cnn_model = CNN()
transformer_model = TransformerModel()

criterion = nn.CrossEntropyLoss()
mlp_optimizer = optim.SGD(mlp_model.parameters(), lr=0.01)
cnn_optimizer = optim.SGD(cnn_model.parameters(), lr=0.01)
transformer_optimizer = optim.SGD(transformer_model.parameters(), lr=0.01)

# Fonction pour valider le modèle
def validate_model(model, valloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in valloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    return accuracy

# Fonction d'entraînement avec validation
def train_model_with_validation(model, optimizer, trainloader, valloader, epochs=5):
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        # Entraînement
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Validation
        val_accuracy = validate_model(model, valloader)
        print(f"Époque {epoch+1}, Perte moyenne: {running_loss / len(trainloader):.4f}, "
              f"Précision validation: {val_accuracy:.2f}%")

# Tester le modèle
def test_model(model, testloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    accuracy = 100 * correct / total
    return accuracy

# Entraîner et valider les modèles
print("Entraînement du modèle MLP...")
train_model_with_validation(mlp_model, mlp_optimizer, trainloader, valloader, epochs=1)
mlp_test_accuracy = test_model(mlp_model, testloader)
print(f"Précision finale MLP sur le jeu de test : {mlp_test_accuracy:.2f}%")

print("\nEntraînement du modèle CNN...")
train_model_with_validation(cnn_model, cnn_optimizer, trainloader, valloader, epochs=1)
cnn_test_accuracy = test_model(cnn_model, testloader)
print(f"Précision finale CNN sur le jeu de test : {cnn_test_accuracy:.2f}%")

print("\nEntraînement du modèle Transformer...")
train_model_with_validation(transformer_model, transformer_optimizer, trainloader, valloader, epochs=1)
transformer_test_accuracy = test_model(transformer_model, testloader)
print(f"Précision finale Transformer sur le jeu de test : {transformer_test_accuracy:.2f}%")

# Comparer les résultats
def plot_comparison(accuracies, model_names):
    plt.bar(model_names, accuracies, color=['blue', 'green', 'orange'])
    plt.ylabel('Précision (%)')
    plt.title('Comparaison des performances des modèles')
    plt.show()

# Afficher la comparaison
accuracies = [mlp_test_accuracy, cnn_test_accuracy, transformer_test_accuracy]
model_names = ['MLP', 'CNN', 'Transformer']
plot_comparison(accuracies, model_names)

# One-Class SVM pour la détection d'anomalies
print("\n" + "="*60)
print("One-Class SVM pour la détection d'anomalies")
print("="*60)

# Préparer les données pour le One-Class SVM
# Entraîner seulement sur une classe (par exemple, chiffre 0)
target_class = 0

# Extraire les données d'entraînement pour la classe cible
train_data_ocsvm = []
train_labels_ocsvm = []
for images, labels in trainloader:
    mask = (labels == target_class)
    if mask.any():
        train_data_ocsvm.append(images[mask].view(mask.sum(), -1).cpu().numpy())
        train_labels_ocsvm.append(labels[mask].cpu().numpy())

X_train_ocsvm = np.vstack(train_data_ocsvm)
print(f"Nombre d'exemples d'entraînement pour la classe {target_class}: {len(X_train_ocsvm)}")

# Extraire les données de test (sauvegarder aussi les images originales pour visualisation)
test_data_ocsvm = []
test_labels_ocsvm = []
test_images_ocsvm = []  # Pour la visualisation
for images, labels in testloader:
    test_data_ocsvm.append(images.view(len(labels), -1).cpu().numpy())
    test_labels_ocsvm.append(labels.cpu().numpy())
    test_images_ocsvm.append(images.cpu())  # Garder les images pour visualisation

X_test_ocsvm = np.vstack(test_data_ocsvm)
y_test_ocsvm = np.hstack(test_labels_ocsvm)
test_images_tensor = torch.cat(test_images_ocsvm, dim=0)  # Concaténer toutes les images
print(f"Nombre d'exemples de test: {len(X_test_ocsvm)}")

# Entraîner le One-Class SVM
print(f"\nEntraînement du One-Class SVM sur la classe {target_class}...")
ocsvm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.1)
ocsvm.fit(X_train_ocsvm)

# Prédictions sur les données de test
# +1 pour les inliers (classe cible), -1 pour les outliers (anomalies)
predictions_ocsvm = ocsvm.predict(X_test_ocsvm)

# Convertir les prédictions: +1 -> classe cible (0), -1 -> autre classe (1)
y_pred_binary = (predictions_ocsvm == -1).astype(int)  # 1 si anomalie, 0 si normal
y_true_binary = (y_test_ocsvm != target_class).astype(int)  # 1 si anomalie, 0 si normal

# Calculer l'accuracy
ocsvm_accuracy = 100 * (y_pred_binary == y_true_binary).mean()
print(f"\nPrécision du One-Class SVM: {ocsvm_accuracy:.2f}%")

# Rapport de classification
print("\nRapport de classification:")
print(classification_report(y_true_binary, y_pred_binary, 
                           target_names=['Classe normale', 'Anomalie']))

# Afficher la matrice de confusion
print("\nMatrice de confusion:")
cm = confusion_matrix(y_true_binary, y_pred_binary)
print(cm)

# Fonction pour visualiser des exemples avec prédictions
def visualize_predictions(images, true_labels, predictions, target_class, num_samples=16):
    """
    Affiche des exemples d'images avec leurs vraies étiquettes et prédictions
    """
    # Sélectionner des indices aléatoires
    indices = random.sample(range(len(images)), min(num_samples, len(images)))
    
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    axes = axes.flatten()
    
    for i, idx in enumerate(indices):
        img = images[idx].squeeze()
        true_label = true_labels[idx]
        pred = predictions[idx]
        
        # Déterminer le statut
        is_normal = (true_label == target_class)
        is_predicted_normal = (pred == 1)  # +1 = normal dans OneClassSVM
        
        # Couleur du titre selon la prédiction
        if is_normal == (pred == 1):
            color = 'green'  # Correct
            status = '✓'
        else:
            color = 'red'  # Incorrect
            status = '✗'
        
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f'Vrai: {true_label} | Préd: {"Normal" if pred == 1 else "Anomalie"} {status}', 
                         color=color, fontsize=9)
        axes[i].axis('off')
    
    plt.suptitle(f'One-Class SVM: Classe normale = {target_class}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

# Afficher des exemples avec prédictions
print("\n" + "="*60)
print("Visualisation des prédictions du One-Class SVM")
print("="*60)
visualize_predictions(test_images_tensor, y_test_ocsvm, predictions_ocsvm, target_class, num_samples=16)
