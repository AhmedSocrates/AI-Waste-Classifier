# realtime_demo.py
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms, models
import numpy as np
from PIL import Image
import time

MODEL_PATH = 'best_model.pth'

# Define the classes manually (same order as training)
class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
LABEL_TO_BIN = {  # map class name -> bin label
    'cardboard': 'Bin A',
    'glass': 'Bin B',
    'metal': 'Bin C',
    'paper': 'Bin D',
    'plastic': 'Bin E',
    'trash': 'Bin F'
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model weights
model = models.resnet18(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, len(class_names)) 
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# Transforms
tf = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

# Start webcam
cap = cv2.VideoCapture(0)  # 0 = default cam
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert BGR (cv2) to PIL Image
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img)
    inp = tf(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(inp)
        probs = F.softmax(out, dim=1)
        prob, pred = torch.max(probs, dim=1)
        pred_class = class_names[int(pred.cpu().numpy())]
        prob_val = float(prob.cpu().numpy())

    # Map to bin instruction
    bin_label = LABEL_TO_BIN.get(pred_class, 'Unknown')
    instruction = f"Move to {bin_label}"

    # Overlay on frame
    cv2.putText(frame, f"Pred: {pred_class} ({prob_val*100:.1f}%)", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    cv2.putText(frame, instruction, (10,65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

    cv2.imshow('SmartWaste - Press Q to quit', frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
