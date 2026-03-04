import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from tokenizers import Tokenizer
from huggingface_hub import hf_hub_download
import os

# ---- Model Definition ----
class EncoderCNN(nn.Module):
    def __init__(self, feature_size=2048, hidden_size=512, dropout=0.5):
        super().__init__()
        self.fc = nn.Linear(feature_size, hidden_size)
        self.bn = nn.BatchNorm1d(hidden_size)
        self.dropout = nn.Dropout(dropout)
    def forward(self, features):
        return self.dropout(F.relu(self.bn(self.fc(features))))

class DecoderGRU(nn.Module):
    def __init__(self, vocab_size, embed_size=256, hidden_size=512, num_layers=2, dropout=0.5):
        super().__init__()
        self.num_layers = num_layers
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
        self.gru = nn.GRU(embed_size, hidden_size, num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0)
        self.fc = nn.Linear(hidden_size, vocab_size)
        self.dropout = nn.Dropout(dropout)
    def forward(self, features, captions, lengths):
        from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
        embeddings = self.dropout(self.embedding(captions))
        hidden = features.unsqueeze(0).repeat(self.num_layers, 1, 1)
        packed = pack_padded_sequence(embeddings, lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed, hidden)
        outputs, _ = pad_packed_sequence(packed_out, batch_first=True)
        return self.fc(outputs)

class ImageCaptioningModel(nn.Module):
    def __init__(self, vocab_size, embed_size=256, hidden_size=512, num_layers=2, dropout=0.5):
        super().__init__()
        self.encoder = EncoderCNN(2048, hidden_size, dropout)
        self.decoder = DecoderGRU(vocab_size, embed_size, hidden_size, num_layers, dropout)
    def forward(self, features, captions, lengths):
        return self.decoder(self.encoder(features), captions, lengths)

# ---- Download & Load Resources ----
# CHANGE THIS to your Hugging Face repo name
HF_REPO = "asheeradnan/image-captioning"

st.set_page_config(page_title="Image Captioning", page_icon="🖼️", layout="centered")

@st.cache_resource
def load_resources():
    device = torch.device("cpu")  # Streamlit Cloud has no GPU
    
    # Download files from Hugging Face
    model_path = hf_hub_download(repo_id=HF_REPO, filename="best_model.pth")
    tokenizer_path = hf_hub_download(repo_id=HF_REPO, filename="wordpiece_tokenizer.json")
    
    # Load tokenizer
    tokenizer = Tokenizer.from_file(tokenizer_path)
    vocab_size = tokenizer.get_vocab_size()
    
    # Load model
    caption_model = ImageCaptioningModel(vocab_size=vocab_size).to(device)
    ckpt = torch.load(model_path, map_location=device)
    caption_model.load_state_dict(ckpt["model_state_dict"])
    caption_model.eval()
    
    # ResNet50 for feature extraction
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet = nn.Sequential(*list(resnet.children())[:-1])
    resnet.to(device).eval()
    
    return caption_model, tokenizer, resnet, device

caption_model, tokenizer, resnet, device = load_resources()

START_ID = tokenizer.token_to_id("[START]")
END_ID = tokenizer.token_to_id("[END]")
NUM_LAYERS = 2

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
])

def generate_caption(image):
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        features = resnet(img_tensor).view(1, -1)
        encoded = caption_model.encoder(features)
        hidden = encoded.unsqueeze(0).repeat(NUM_LAYERS, 1, 1)
        input_token = torch.LongTensor([START_ID]).to(device)
        generated = []
        for _ in range(50):
            embedded = caption_model.decoder.embedding(input_token).unsqueeze(1)
            output, hidden = caption_model.decoder.gru(embedded, hidden)
            logits = caption_model.decoder.fc(output.squeeze(1))
            pred_id = logits.argmax(1).item()
            if pred_id == END_ID:
                break
            generated.append(pred_id)
            input_token = torch.LongTensor([pred_id]).to(device)
    return tokenizer.decode(generated, skip_special_tokens=True)

# ---- Streamlit UI ----
st.title("🖼️ Image Captioning with Deep Learning")
st.write("Upload an image and our Seq2Seq model (GRU decoder) will generate a caption!")

uploaded = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    if st.button("🔮 Generate Caption"):
        with st.spinner("Generating caption..."):
            caption = generate_caption(image)
        st.success(f"**Generated Caption:** {caption}")

st.sidebar.header("ℹ️ About")
st.sidebar.info(
    "**Model:** Seq2Seq (Encoder-Decoder)\n\n"
    "**Encoder:** Linear projection of ResNet50 features\n\n"
    "**Decoder:** 2-layer GRU\n\n"
    "**Tokenizer:** WordPiece\n\n"
    "**Dataset:** Flickr30k"
)