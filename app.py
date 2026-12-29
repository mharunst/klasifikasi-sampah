import streamlit as st, torch
from PIL import Image, ImageOps
from torchvision import models

ckpt = torch.load("best.pt", map_location="cpu")
model = models.resnet18()
model.fc = torch.nn.Linear(model.fc.in_features, len(ckpt["classes"]))
model.load_state_dict(ckpt["model"])
model.eval()
tf = models.ResNet18_Weights.DEFAULT.transforms()

st.title("Klasifikasi Sampah")
file = st.file_uploader("Unggah foto", type=["jpg", "jpeg", "png"])
if file:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(img)
    with torch.no_grad():
        prob = model(tf(img).unsqueeze(0)).softmax(1)[0]
    i = prob.argmax().item()
    st.success(f"{ckpt['classes'][i]} ({prob[i].item():.1%})")