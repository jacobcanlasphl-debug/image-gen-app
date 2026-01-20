
import streamlit as st
from diffusers import StableDiffusionPipeline
import torch
from PIL import Image

# --- PAGE CONFIG ---
st.set_page_config(page_title="Text-to-Image Generator", page_icon="🎨")
st.title("🎨 Text-to-Image Generator with Stable Diffusion (pledge: will NOT use for malicious purposes)")
st.write("Enter a prompt and output an image twin :)")

# --- INPUT ---
prompt = st.text_input("What do you want to create?:", "A futuristic city at sunset, sci-fi style")

# --- GENERATE BUTTON ---
if st.button("Generate!"):
    if prompt.strip() == "":
        st.warning("Enter something twin!")
    else:
        with st.spinner("Generating masterpiece... (first run may take a minute)"):
            # Detect device
            device = "cuda" if torch.cuda.is_available() else "cpu"
            # Use float16 for GPU, float32 for CPU
            dtype = torch.float16 if device == "cuda" else torch.float32

            # Load the Stable Diffusion pipeline
            pipe = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=dtype
            )
            pipe = pipe.to(device)

            # Generate image
            with torch.autocast(device) if device == "cuda" else torch.no_grad():
                image = pipe(prompt).images[0]

            # Display image
            st.image(image, caption="Nice job twin, you created a masterpiece!", use_column_width=True)

            # Save image
            image.save("generated_image.png")
            st.success("✅ Image generated and saved as 'generated_image.png'!")
