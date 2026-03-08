import torch
from torchvision import transforms
from PIL import Image

# Import the model architecture
from model import DeepFakeCNN

def load_model(model_path, device):
    """
    Load the trained PyTorch model.
    """
    model = DeepFakeCNN()
    # Load the state dict (weights)
    # Using map_location to ensure it loads correctly regardless of CPU/GPU
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval() # Set model to evaluation mode
    return model

def predict_image(model, image_path, device):
    """
    Make a prediction on a single image.
    """
    # Define the same transformations used during training (minus augmentation)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Load and preprocess the image
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0) # Add batch dimension: (1, 3, 224, 224)
    input_tensor = input_tensor.to(device)

    # Perform inference
    with torch.no_grad():
        output = model(input_tensor)
        # Model outputs raw logits, pass through sigmoid for probability
        probability = torch.sigmoid(output).item()
        
    return probability

if __name__ == "__main__":
    # Example usage:
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # trained_model = load_model("../models/deepfake_model.pth", device)
    # prob = predict_image(trained_model, "path/to/test/image.jpg", device)
    # print(f"Probability of being fake: {prob:.4f}")
    print("Run `predict_image` with valid model and image paths.")
