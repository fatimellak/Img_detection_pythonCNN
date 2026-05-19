# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
# pyrefly: ignore [missing-import]
import torch.optim as optim
# pyrefly: ignore [missing-import]
from torchvision import datasets, transforms
# pyrefly: ignore [missing-import]
from torch.utils.data import DataLoader
import os
import cv2
# pyrefly: ignore [missing-import]
from PIL import Image

# ---------------- DEVICE ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- DATA ----------------
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

script_dir = os.path.dirname(os.path.abspath(__file__))
train_path = os.path.join(script_dir, "train")
test_path = os.path.join(script_dir, "test")

train_data = datasets.ImageFolder(train_path, transform=transform)
test_data = datasets.ImageFolder(test_path, transform=transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
test_loader = DataLoader(test_data, batch_size=32)

print("Classes:", train_data.classes)

# ---------------- MODEL ----------------
class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 32, 3),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 14 * 14, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

model = CNN().to(device)

# ---------------- TRAIN ----------------
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("Training started...")

epochs = 5

for epoch in range(epochs):
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.float().view(-1, 1).to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item()}")

# ---------------- CAMERA ----------------
print("Starting camera...")

model.eval()

cap = cv2.VideoCapture(0)

# Map 'class1' and 'class2' to their real names with beautiful emojis
class_mapping = {
    'class1': '🍎 Apple',
    'class2': '🍌 Banana'
}
classes = [class_mapping.get(c, c) for c in train_data.classes]

while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Warning: Could not read frame from camera. Make sure your camera is connected and not in use.")
        break

    cv2.imshow("frame", frame)

    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)

    output_val = output.item()
    if output_val < 0.3:
        confidence = (1 - output_val) * 100
        print(f"🍎 Apple ({confidence:.1f}%)")
    elif output_val > 0.7:
        confidence = output_val * 100
        print(f"🍌 Banana ({confidence:.1f}%)")
    else:
        print("🤷 Nothing / Unknown")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()