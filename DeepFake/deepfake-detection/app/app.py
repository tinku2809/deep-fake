import streamlit as st
import cv2
import os
import tempfile
import torch
import sys

# Add the src directory to the python path so we can import our modules
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from face_detector import extract_faces_from_video
from predict import load_model, predict_image

# --- Streamlit App Configuration ---
st.set_page_config(
    page_title="Deepfake Video Detector",
    page_icon="🕵️",
    layout="centered"
)

st.title("🕵️ Deepfake Video Detector")
st.write("Upload a video and our CNN model will extract faces from the frames to determine if it is Real or Fake.")

# --- Define Paths and Device ---
# Streamlit runs from the root or app/ dir typically, better to use absolute paths based on __file__
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "models", "deepfake_model.pth")
TEMP_FACES_DIR = os.path.join(BASE_DIR, "temp_faces")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- UI Sidebar ---
st.sidebar.header("Settings")
frame_skip = st.sidebar.slider("Frame Extraction Interval", min_value=1, max_value=60, value=15, help="Extract 1 face per N frames. Lower values are more accurate but take longer.")
confidence_threshold = st.sidebar.slider("Fake Threshold", min_value=0.1, max_value=0.9, value=0.5, step=0.05, help="Probability threshold to classify a face as Fake.")

# --- Main App Logic ---
uploaded_video = st.file_uploader("Choose a video file...", type=["mp4", "mov", "avi", "mkv"])

if uploaded_video is not None:
    # 1. Display the uploaded video
    st.video(uploaded_video)
    
    if st.button("Analyze Video", type="primary"):
        with st.status("Analyzing Video...", expanded=True) as status:
            try:
                # 2. Save the uploaded file to a temporary location
                st.write("📁 Saving temporary video file...")
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
                    temp_video.write(uploaded_video.read())
                    temp_video_path = temp_video.name
                
                # Create a temporary directory for extracted faces if it doesn't exist
                os.makedirs(TEMP_FACES_DIR, exist_ok=True)
                
                # Clear out any old faces from previous runs
                for f in os.listdir(TEMP_FACES_DIR):
                    os.remove(os.path.join(TEMP_FACES_DIR, f))

                # 3. Extract faces using our existing script
                st.write(f"🎞️ Extracting faces (Processing 1 in every {frame_skip} frames)...")
                extract_faces_from_video(
                    video_path=temp_video_path, 
                    output_dir=TEMP_FACES_DIR, 
                    frame_skip=frame_skip
                )
                
                extracted_images = [f for f in os.listdir(TEMP_FACES_DIR) if f.endswith('.jpg')]
                
                if not extracted_images:
                    st.error("No faces could be detected in the video. The model cannot analyze videos without clear faces.")
                    status.update(label="Analysis Failed", state="error", expanded=True)
                else:
                    st.write(f"🧑 Found {len(extracted_images)} face(s) to analyze.")
                    
                    # 4. Load Model
                    st.write("🧠 Loading CNN Model...")
                    if not os.path.exists(MODEL_PATH):
                        st.error(f"Trained model not found at {MODEL_PATH}. Have you trained it yet?")
                        status.update(label="Error: Missing Model", state="error", expanded=True)
                        st.stop()
                        
                    model = load_model(MODEL_PATH, device)

                    # 5. Run Prediction on all extracted faces
                    st.write("🔍 Running Inference...")
                    fake_count = 0
                    real_count = 0
                    total_faces = len(extracted_images)
                    
                    progress_bar = st.progress(0)
                    for i, img_name in enumerate(extracted_images):
                        img_path = os.path.join(TEMP_FACES_DIR, img_name)
                        
                        # Get probability from predict script
                        prob_fake = predict_image(model, img_path, device)
                        
                        if prob_fake >= confidence_threshold:
                            fake_count += 1
                        else:
                            real_count += 1
                            
                        progress_bar.progress((i + 1) / total_faces)

                    status.update(label="Analysis Complete!", state="complete", expanded=False)

                    # --- Display Final Results ---
                    st.markdown("---")
                    st.subheader("Results")
                    
                    # Calculate overall score based on the ratio of fake frames
                    percentage_fake = (fake_count / total_faces) * 100
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total Faces Analyzed", total_faces)
                    col2.metric("Real Faces Detected", real_count)
                    col3.metric("Fake Faces Detected", fake_count)
                    
                    # Decision logic based on percentage of frames classified as fake
                    st.markdown("### Final Verdict:")
                    if percentage_fake > 30: # If more than 30% of frames are fake, flag the video
                        st.error(f"🚨 **ALERT!** This video is likely a DEEPFAKE. ({percentage_fake:.1f}% of analyzed faces classified as fake)")
                    else:
                        st.success(f"✅ **SAFE!** This video is likely REAL. (Only {percentage_fake:.1f}% of analyzed faces classified as fake)")
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
                status.update(label="Error Occurred", state="error", expanded=True)
            
            finally:
                # Cleanup: Delete the temporary video file
                if 'temp_video_path' in locals() and os.path.exists(temp_video_path):
                    os.remove(temp_video_path)

st.caption("Note: This tool requires a pre-trained PyTorch model (`models/deepfake_model.pth`). Make sure you have trained the model before analyzing videos.")
