Took 31,783 images from the Flickr30k dataset (each with 5 human-written captions), extracted visual features using ResNet50, and trained a GRU-based decoder to generate captions word by word.

Sounds simple? It wasn't😅

Some things that actually helped:

→ Pre-computing image features saved me hours of GPU time
→ Label smoothing (just one line of code) cut my overfitting problem in half
→ Cosine annealing gave way better results than manually tuning the learning rate
→ My browser literally crashed during training on Kaggle because of too many log outputs — had to debug THAT too lol

The final model (~10M parameters) scores:
• BLEU-1: 0.63
• BLEU-4: 0.19
• Token F1: 0.51

No attention mechanism. No transformers. Just a clean encoder-decoder with a well-tuned training pipeline.

I also deployed it as a live web app using Streamlit where you can upload any image and get a caption instantly.

Biggest lesson? You don't always need the fanciest architecture. A simple model with the right training tricks can get you surprisingly far.

Try it out 
🔗 Live Demo: [https://lnkd.in/dR9gnazd]
💻 Code: [https://lnkd.in/d2e3GWeA]
📝 Full writeup: [https://lnkd.in/d5xERCMg]
