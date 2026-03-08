import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from model import DeepFakeCNN

class DeepFakeDataset(Dataset):
    """
    Custom Dataset for loading real and fake face images.
    """
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []

        # Assuming directory structure:
        # data_dir/
        #   ├── real/
        #   └── fake/
        
        real_dir = os.path.join(data_dir, 'real')
        fake_dir = os.path.join(data_dir, 'fake')

        # Load real images (Label: 0)
        if os.path.exists(real_dir):
            for filename in os.listdir(real_dir):
                if filename.endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(real_dir, filename))
                    self.labels.append(0.0) # Float for BCEWithLogitsLoss

        # Load fake images (Label: 1)
        if os.path.exists(fake_dir):
            for filename in os.listdir(fake_dir):
                if filename.endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(fake_dir, filename))
                    self.labels.append(1.0) # Float for BCEWithLogitsLoss

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Open image and convert to RGB
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, torch.tensor([label], dtype=torch.float32)

def train_model(data_dir, num_epochs=10, batch_size=32, learning_rate=0.001, model_save_path="../models/deepfake_model.pth"):
    """
    Train the DeepFakeCNN model.
    """
    # 1. Setup Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Define Transformations
    # The CNN expects 224x224 input. We also add some basic data augmentation.
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # ImageNet stats
    ])

    # 3. Create Dataset and DataLoader
    print(f"Loading dataset from {data_dir}...")
    dataset = DeepFakeDataset(data_dir=data_dir, transform=transform)
    
    if len(dataset) == 0:
        print("Error: No images found in the dataset directory. Ensure 'real' and 'fake' subfolders exist and contain images.")
        return

    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    print(f"Total training samples: {len(dataset)}")

    # 4. Initialize Model, Loss Function, and Optimizer
    model = DeepFakeCNN().to(device)
    # Using BCEWithLogitsLoss because the model outputs raw logits (no sigmoid at the end)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # 5. Training Loop
    print("Starting training...")
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            # Zero the parameter gradients
            optimizer.zero_grad()

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward pass and optimize
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            
            # Calculate accuracy
            # Apply sigmoid to logits to get probabilities, then round to 0 or 1
            predicted = torch.round(torch.sigmoid(outputs))
            correct_predictions += (predicted == labels).sum().item()
            total_predictions += labels.size(0)

        # Calculate epoch statistics
        epoch_loss = running_loss / len(dataset)
        epoch_acc = correct_predictions / total_predictions
        
        print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {epoch_loss:.4f} - Accuracy: {epoch_acc:.4f}")

    # 6. Save the trained model
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    torch.save(model.state_dict(), model_save_path)
    print(f"Training complete! Model saved to {model_save_path}")

if __name__ == "__main__":
    # Example usage:
    # Ensure you are running this from the src/ directory or adjust paths accordingly
    # data_directory = "../dataset"
    # train_model(data_dir=data_directory, num_epochs=10, batch_size=32)
    print("Run `train_model` with valid dataset paths.")
