## 📋 Description

Ce projet implémente une étude comparative de trois architectures d'apprentissage profond appliquées à la classification d'images MNIST :

1. **MLP (Multi-Layer Perceptron)** - Réseau de neurones entièrement connecté
2. **CNN (Convolutional Neural Network)** - Réseau de neurones à convolution
3. **Transformer** - Architecture basée sur l'attention avec encodage positionnel

Le projet inclut également une implémentation de **One-Class SVM** pour la détection d'anomalies.

## 🎯 Objectifs

- Comparer les performances de différentes architectures de deep learning sur MNIST
- Implémenter un réseau MLP, CNN et Transformer from scratch avec PyTorch
- Utiliser le One-Class SVM pour détecter les anomalies (chiffres différents de la classe cible)
- Visualiser et analyser les résultats

## 🛠️ Technologies Utilisées

- **Python 3.x**
- **PyTorch** - Framework de deep learning
- **torchvision** - Pour le dataset MNIST
- **scikit-learn** - Pour le One-Class SVM
- **matplotlib** - Pour la visualisation
- **numpy** - Pour le calcul numérique

## 📁 Structure du Projet

```
MNIST-Classification-And-Anomaly-Detection/
├── MLP_NN_CNN_Transformers.py   # Code principal
├── pyproject.toml             # Configuration du projet
├── data/                      # Données MNIST
│   └── MNIST/
│       └── raw/
│           ├── t10k-images-idx3-ubyte
│           ├── t10k-labels-idx1-ubyte
│           ├── train-images-idx3-ubyte
│           └── train-labels-idx1-ubyte
└── README.md                  # Ce fichier
```

## 🏗️ Architectures Implémentées

### 1. MLP (Multi-Layer Perceptron)
```
Input (28×28) → Flatten (784) → FC (128) → ReLU → FC (64) → ReLU → FC (10)
```
- Architecture simple à 3 couches fully-connected
- Aplatit l'image en vecteur 1D

### 2. CNN (Convolutional Neural Network)
```
Input (1×28×28) → Conv2d (32) → ReLU → MaxPool → Conv2d (64) → ReLU → MaxPool → 
Flatten → FC (128) → ReLU → FC (64) → ReLU → FC (10)
```
- 2 couches de convolution avec pooling
- Préserve la structure spatiale des images

### 3. Transformer
```
Input (28×28) → Patches (2×2) → Embedding (32) → Positional Encoding → 
TransformerEncoder (2 layers, 4 heads) → Global Pooling → FC (10)
```
- Divise l'image en patches de 2×2 (196 patches au total)
- Utilise l'encodage positionnel fixe
- 2 couches d'encodeur avec 4 têtes d'attention

### 4. One-Class SVM
- Entraîné uniquement sur une classe cible (par défaut : chiffre 0)
- Détecte les anomalies (les autres chiffres)
- Utilise un kernel RBF avec `nu=0.1`

## 🚀 Installation

### Prérequis

Assurez-vous d'avoir Python 3.8+ installé.

### 1. Créer un environnement virtuel

```bash
# Créer l'environnement virtuel
python3 -m venv .venv

# Activer l'environnement virtuel
# Sur macOS/Linux :
source .venv/bin/activate

# Sur Windows :
venv\Scripts\activate
```

**Avec conda :**

```bash
# Créer l'environnement conda
conda create -n deep-learning python=3.10

# Activer l'environnement
conda activate deep-learning
```

### 2. Installation des dépendances

Une fois l'environnement virtuel activé, installez les dépendances :

**Avec pip :**

```bash
pip install -e .
```

**Ou installer les dépendances directement**

```bash
pip install torch torchvision matplotlib numpy scikit-learn certifi
```

**Avec conda :**

```bash
conda install pytorch torchvision matplotlib numpy scikit-learn certifi -c pytorch
```

### 3. Vérifier l'installation

Vous pouvez vérifier que PyTorch est correctement installé avec :

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

## 💻 Utilisation

### Exécution du script complet

```bash
python MLP_NN_CNN_Transformers.py
```

### Ce que fait le script

1. **Chargement des données** : Télécharge et prépare MNIST (60,000 images d'entraînement, 10,000 de test)
2. **Visualisation** : Affiche 10 images aléatoires du dataset
3. **Entraînement** : 
   - Divise les données en train (50,000), validation (10,000) et test (10,000)
   - Entraîne chaque modèle (MLP, CNN, Transformer) pour 1 époque par défaut
   - Affiche la perte et la précision de validation à chaque époque
4. **Évaluation** : Teste chaque modèle sur le jeu de test
5. **Comparaison** : Affiche un graphique comparatif des performances
6. **Détection d'anomalies** : 
   - Entraîne un One-Class SVM sur la classe 0
   - Évalue la détection d'anomalies sur le jeu de test
   - Affiche un rapport de classification et une matrice de confusion
   - Visualise 16 exemples avec leurs prédictions

## 📊 Résultats Attendus

Les performances typiques après 1 époque d'entraînement :

| Modèle       | Précision (approx.) |
|--------------|---------------------|
| MLP          | ~95%                |
| CNN          | ~97-98%             |
| Transformer  | ~92-95%             |

**Note** : Le CNN performe généralement mieux grâce à ses convolutions qui exploitent la structure spatiale des images.

## 🔧 Personnalisation

### Modifier le nombre d'époques

Dans le fichier [MLP_NN_CNN_Transformers.py](MLP_NN_CNN_Transformers.py), modifiez les appels à `train_model_with_validation` :

```python
train_model_with_validation(mlp_model, mlp_optimizer, trainloader, valloader, epochs=5)
```

### Changer la classe cible pour One-Class SVM

Modifiez la variable `target_class` dans le code :

```python
target_class = 5  # Pour détecter les anomalies par rapport au chiffre 5
```

### Ajuster l'hyperparamètre du One-Class SVM

Modifiez le paramètre `nu` (taux d'outliers attendu) :

```python
ocsvm = OneClassSVM(kernel='rbf', gamma='scale', nu=0.2)  # nu entre 0 et 1
```

## 🖼️ Visualisations

Le script génère plusieurs visualisations :

1. **Images aléatoires** : 10 images du dataset avec leurs labels
2. **Comparaison des performances** : Graphique en barres comparant les précisions
3. **Prédictions One-Class SVM** : 16 exemples avec prédictions (✓ correct, ✗ incorrect)

## 📝 Notes Techniques

### Configuration GPU/CPU

Le code détecte automatiquement si un GPU CUDA est disponible :

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
```

### SSL Configuration

Le code configure SSL pour le téléchargement sécurisé des données :

```python
ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())
```

### Normalisation MNIST

Les images sont normalisées avec les paramètres standards de MNIST :
- Moyenne : 0.1307
- Écart-type : 0.3081

## 🐛 Dépannage

### Erreur de téléchargement MNIST

Si le téléchargement échoue, téléchargez manuellement depuis [MNIST Database](http://yann.lecun.com/exdb/mnist/) et placez les fichiers dans `./data/MNIST/raw/`.

### Erreur de mémoire

Si vous manquez de mémoire :
- Réduisez la taille du batch : `batch_size=32` au lieu de 64
- Réduisez le nombre d'époques
- Entraînez les modèles séparément

### Performances faibles

- Augmentez le nombre d'époques (5-10 recommandé)
- Ajustez le learning rate
- Essayez d'autres optimiseurs (Adam au lieu de SGD)
