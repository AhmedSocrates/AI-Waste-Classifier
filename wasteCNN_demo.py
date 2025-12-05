# realtime_wastecnn.py
import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from train_wastecnn import WasteCNN, class_names  # Import the strong model

MODEL_PATH = 'wastecnn_best_model.pth'

LABEL_TO_BIN = {
    'cardboard': 'Bin F',
    'glass': 'Bin D',
    'metal': 'Bin C',
    'paper': 'Bin B',
    'plastic': 'Bin A',
    'trash': 'Bin E'
}

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load model
model = WasteCNN(num_classes=len(class_names))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# Image transform (match training)
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225]),
])

# Webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert BGR to RGB
    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(img)
    inp = tf(img_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(inp)
        probs = F.softmax(out, dim=1)
        prob_val, pred_idx = torch.max(probs, dim=1)
        pred_class = class_names[pred_idx.item()]
        prob_val = prob_val.item()

    bin_label = LABEL_TO_BIN.get(pred_class, 'Unknown')
    instruction = f"Move to {bin_label}"

    # Overlay predictions and instructions on frame
    cv2.putText(frame, f"Pred: {pred_class} ({prob_val*100:.1f}%)", (10,30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)
    cv2.putText(frame, instruction, (10,65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)

    cv2.imshow('SmartWaste - Press Q to quit', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
