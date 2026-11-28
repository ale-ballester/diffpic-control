import cv2

def save_frame(video_path, frame_number, output_path):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total number of frames: {total_frames}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    if ret:
        cv2.imwrite(output_path, frame)
    cap.release()

# Example: Save frame 150
save_frame('plots/1d1v/mppi_color/animations/phase_x1_v1.mp4', 75, 'phase_mppi_color_15.png')