import face_recognition
import cv2
import numpy as np
from moviepy.editor import VideoFileClip, AudioFileClip

# Paths to your files
input_video_path = 'input_video.mp4'
face_image_path = 'face_image.jpg'
output_video_path = 'output_video.mp4'

# Load and encode the face you want to swap in
new_face_image = face_recognition.load_image_file(face_image_path)
new_face_encoding = face_recognition.face_encodings(new_face_image)[0]

# Capture the video
video_capture = cv2.VideoCapture(input_video_path)
fps = video_capture.get(cv2.CAP_PROP_FPS)
frame_width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Video writer to save processed video
out = cv2.VideoWriter('temp_output.mp4', 
                      cv2.VideoWriter_fourcc(*'mp4v'), 
                      fps, (frame_width, frame_height))

# Extract face to swap
new_face_landmarks = face_recognition.face_landmarks(new_face_image)[0]
new_face_points = np.array(new_face_landmarks['chin'] + 
                           new_face_landmarks['left_eyebrow'] + 
                           new_face_landmarks['right_eyebrow'] +
                           new_face_landmarks['nose_bridge'] +
                           new_face_landmarks['nose_tip'] +
                           new_face_landmarks['left_eye'] + 
                           new_face_landmarks['right_eye'] +
                           new_face_landmarks['top_lip'] +
                           new_face_landmarks['bottom_lip'])

while True:
    ret, frame = video_capture.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Detect faces and landmarks in the current frame
    face_locations = face_recognition.face_locations(rgb_frame)
    face_landmarks_list = face_recognition.face_landmarks(rgb_frame)

    if face_landmarks_list:
        for face_landmarks in face_landmarks_list:
            # Original face landmarks
            original_face_points = np.array(face_landmarks['chin'] + 
                                            face_landmarks['left_eyebrow'] + 
                                            face_landmarks['right_eyebrow'] +
                                            face_landmarks['nose_bridge'] +
                                            face_landmarks['nose_tip'] +
                                            face_landmarks['left_eye'] + 
                                            face_landmarks['right_eye'] +
                                            face_landmarks['top_lip'] +
                                            face_landmarks['bottom_lip'])

            # Calculate convex hulls
            hull_original = cv2.convexHull(original_face_points)
            hull_new = cv2.convexHull(new_face_points)

            # Compute Delaunay triangulation
            rect = cv2.boundingRect(hull_original)
            subdiv = cv2.Subdiv2D(rect)
            subdiv.insert(hull_original.tolist())
            triangles = subdiv.getTriangleList().astype(np.int32)

            indexes_triangles = []
            for t in triangles:
                pts = []
                for i in range(0, 6, 2):
                    pt = (t[i], t[i + 1])
                    idx = np.where((original_face_points == pt).all(axis=1))
                    if idx[0].size != 0:
                        pts.append(idx[0][0])
                if len(pts) == 3:
                    indexes_triangles.append(pts)

            # Face swapping by triangulation
            img2_new_face = np.zeros_like(frame)
            for triangle_index in indexes_triangles:
                tr1_pts = np.float32([new_face_points[i] for i in triangle_index])
                tr2_pts = np.float32([original_face_points[i] for i in triangle_index])

                # Warp triangles
                matrix = cv2.getAffineTransform(tr1_pts, tr2_pts)
                warped_triangle = cv2.warpAffine(new_face_image, matrix, (frame.shape[1], frame.shape[0]))
                mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
                cv2.fillConvexPoly(mask, np.int32(tr2_pts), 255)

                warped_triangle = cv2.bitwise_and(warped_triangle, warped_triangle, mask=mask)
                img2_new_face = cv2.add(img2_new_face, warped_triangle)

            # Create seamless clone
            center_face = np.mean(hull_original, axis=0).astype(int)
            frame = cv2.seamlessClone(img2_new_face, frame, mask, tuple(center_face), cv2.NORMAL_CLONE)

    # Write frame
    out.write(frame)

# Release video resources
video_capture.release()
out.release()

# Merge audio from original video to swapped video
original_video_clip = VideoFileClip(input_video_path)
swapped_video_clip = VideoFileClip('temp_output.mp4')
swapped_video_clip = swapped_video_clip.set_audio(original_video_clip.audio)
swapped_video_clip.write_videofile(output_video_path, codec='libx264', audio_codec='aac')

print("Face swapping complete. Video saved as", output_video_path)
