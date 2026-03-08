import torch
import torch.nn as nn

class DeepFakeCNN(nn.Module):
    """
    A Convolutional Neural Network for binary classification of deepfake images.
    Input: (Batch Size, 3, 224, 224)
    Output: (Batch Size, 1) - Raw logits (real or fake)
    """
    def __init__(self):
        super(DeepFakeCNN, self).__init__()
        
        # Feature extraction layers
        self.conv_layers = nn.Sequential(
            # Block 1
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # Out: (32, 112, 112)
            
            # Block 2
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # Out: (64, 56, 56)
            
            # Block 3
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # Out: (128, 28, 28)
            
            # Block 4
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2), # Out: (256, 14, 14)

            # Block 5
            nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_features=512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # Out: (512, 7, 7)
        )
        
        # Classification layers
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=512 * 7 * 7, out_features=1024),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            
            nn.Linear(in_features=1024, out_features=256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            
            # Output layer: 1 logit for BCEWithLogitsLoss
            nn.Linear(in_features=256, out_features=1)
        )

    def forward(self, x):
        """
        Forward pass of the network.
        :param x: Input tensor of shape (B, 3, 224, 224)
        :return: Output tensor of shape (B, 1)
        """
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x

if __name__ == "__main__":
    # Quick sanity check for the model architecture
    model = DeepFakeCNN()
    print("Model Architecture:")
    print(model)
    
    # Test with a dummy tensor (Batch size 1, 3 color channels, 224x224 image)
    dummy_input = torch.randn(1, 3, 224, 224)
    output = model(dummy_input)
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape} (Logits for binary classification)")
