import cv2
import os

def extract_faces_from_video(video_path, output_dir, frame_skip=10):
    """
    Extract frames from a video, detect faces, and save them.
    
    :param video_path: Path to the input video file.
    :param output_dir: Directory where extracted faces will be saved.
    :param frame_skip: Process every Nth frame to save time/space.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Load OpenCV's pre-trained Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    frame_count = 0
    saved_face_count = 0
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    while True:
        ret, frame = cap.read()
        if not ret:
            break  # End of video

        # Process only every `frame_skip` frame
        if frame_count % frame_skip == 0:
            # Convert frame to grayscale for face detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Detect faces in the frame
            faces = face_cascade.detectMultiScale(
                gray, 
                scaleFactor=1.1, 
                minNeighbors=5, 
                minSize=(30, 30)
            )

            for i, (x, y, w, h) in enumerate(faces):
                # Optionally add some padding around the face
                padding = 20
                
                # Ensure we don't go outside image boundaries
                start_y = max(0, y - padding)
                end_y = min(frame.shape[0], y + h + padding)
                start_x = max(0, x - padding)
                end_x = min(frame.shape[1], x + w + padding)
                
                # Crop the face from the original frame
                face_img = frame[start_y:end_y, start_x:end_x]
                
                # Resize to target size for CNN model (224x224)
                face_img_resized = cv2.resize(face_img, (224, 224))

                # Save the extracted face image
                output_filename = os.path.join(output_dir, f"{video_name}_frame{frame_count}_face{i}.jpg")
                cv2.imwrite(output_filename, face_img_resized)
                saved_face_count += 1
                
        frame_count += 1

    cap.release()
    print(f"Extraction complete! Saved {saved_face_count} faces to {output_dir}")

if __name__ == "__main__":
    # Example usage:
    # Set these to actual paths on your system before running
    # extract_faces_from_video("path/to/my/video.mp4", "../dataset/real", frame_skip=15)
    print("Run `extract_faces_from_video` with valid paths.")
